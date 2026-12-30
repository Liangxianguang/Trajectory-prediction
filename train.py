"""Train KDL-Net with closed-loop decoding and mixed validation ADE selection."""
import argparse
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from config import CFG, DATA_DIR, DEVICE_CHOICES, ROOT, SEEDS
from dataset import TrajectoryDataset
from evaluate import fp32
from losses import multitask_loss
from model import KDLNet, load_checkpoint, resolve_device


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_optimizer(model):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith('.bias') or any(
                key in name.lower() for key in ('norm', 'pos_enc', 'alibi', 'anchor_gate')):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW([dict(params=decay, weight_decay=CFG.weight_decay),
                              dict(params=no_decay, weight_decay=0.)], lr=CFG.lr)


def build_scheduler(optimizer, epochs):
    def lr_factor(ep):
        if ep < CFG.warmup_epochs:
            return float(ep + 1) / CFG.warmup_epochs
        progress = float(ep - CFG.warmup_epochs) / max(1, epochs - CFG.warmup_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return CFG.min_lr_ratio + (1.0 - CFG.min_lr_ratio) * cosine
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def train_batch(model, batch, optimizer, scaler, generator):
    device = next(model.parameters()).device
    features, history, *targets = (x.to(device) for x in batch[:-1])
    # A single batch is one optimizer step. Replay the same dropout masks on overflow.
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
           torch.cuda.get_rng_state_all() if scaler.is_enabled() else None, generator.get_state())
    for retry in range(9):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            output = model(features, history, teacher_forcing_ratio=CFG.TF)
            loss = multitask_loss(output, targets)[0]
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.gradient_clip)
        if torch.isfinite(norm):
            scaler.step(optimizer)
            scaler.update()
            return loss.item()
        if retry == 8 or not scaler.is_enabled():
            raise FloatingPointError('Non-finite gradients after AMP retries')
        scaler.update(new_scale=scaler.get_scale() / 2)
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        torch.cuda.set_rng_state_all(rng[3])
        generator.set_state(rng[4])


@torch.no_grad()
def validate(model, loader, dataset):
    model.eval()
    device = next(model.parameters()).device
    mean, std = (torch.as_tensor(x, device=device) for x in (dataset.mean, dataset.std))
    errors = []
    for batch in loader:
        features, history, pos, vel, acc, future = (x.to(device) for x in batch)
        output = model(features, history, teacher_forcing_ratio=CFG.TF)
        losses = multitask_loss(output, (pos, vel, acc))
        if not all(torch.isfinite(v) for v in losses):
            raise FloatingPointError('Non-finite validation loss')
        prediction = output[0] * std + mean + history[:, -1:]
        errors.append(torch.linalg.vector_norm(prediction - future, dim=-1).cpu().numpy())
    distance = np.concatenate(errors).astype(np.float64)
    if len(distance) != len(loader.dataset) or not np.isfinite(distance).all():
        raise ValueError('Invalid validation coverage or predictions')
    return float(distance.mean()), float(distance[:, -1].mean())


def train(seed, epochs, out_dir, data_dir, *, smoke=False, device='auto'):
    if epochs < 1:
        raise ValueError('epochs must be positive')
    directory = Path(out_dir).resolve() / f'seed_{seed}'
    path = directory / 'best.pt'
    if path.exists():
        raise FileExistsError(f'Choose a fresh --out-dir for {path}')
    device = resolve_device(device)
    fp32()
    training, validation = (TrajectoryDataset(data_dir, split) for split in ('train', 'val'))
    seed_everything(seed)
    model = KDLNet().to(device)
    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer, epochs)
    amp = CFG.amp and device.type == 'cuda'
    if hasattr(torch.amp, 'GradScaler'):
        scaler = torch.amp.GradScaler('cuda', init_scale=CFG.init_scale, enabled=amp)
    else:
        scaler = torch.cuda.amp.GradScaler(init_scale=CFG.init_scale, enabled=amp)
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = training, validation
    if smoke:
        train_set, val_set = Subset(training, range(4)), Subset(validation, range(4))
        initial = model.position_head.weight.detach().clone()
    loader = DataLoader(train_set, batch_size=CFG.batch_size, shuffle=True,
                        generator=generator, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=CFG.batch_size, shuffle=False, num_workers=0)
    config = dict(asdict(CFG), seed=seed, epochs=epochs, model='KDL-Net', amp=amp,
                  normalization_sha256=hashlib.sha256(
                      (Path(data_dir) / 'normalization.json').read_bytes()).hexdigest())
    directory.mkdir(parents=True, exist_ok=True)
    best = math.inf
    for e in range(epochs):
        seed_everything(seed * 1000003 + e)
        model.train()
        total = 0.
        for batch in loader:
            total += train_batch(model, batch, optimizer, scaler, generator) * len(batch[0])
        ade, fde = validate(model, val_loader, validation)
        lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        saved = ''
        if ade < best - 1e-6:
            best = ade
            with TemporaryDirectory(dir=directory) as tmp:
                candidate = Path(tmp) / 'best.pt'
                torch.save(dict(state_dict=model.state_dict(), config=config), candidate)
                candidate.replace(path)
            saved = ' | saved best.pt'
        print(f'seed {seed} | {e+1:3d}/{epochs} | loss {total/len(train_set):.6f} | '
              f'val ADE {ade:.6f} FDE {fde:.6f} | lr {lr:.2e}{saved}', flush=True)
    if smoke:
        assert scaler.is_enabled() == amp and not torch.equal(initial, model.position_head.weight)
        restored = load_checkpoint(path, device)
        for name, tensor in model.state_dict().items():
            assert torch.equal(tensor, restored.state_dict()[name]), name
        assert validate(restored, val_loader, validation) == (ade, fde)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument('--seed', type=int, default=SEEDS[0])
    seeds.add_argument('--seeds', type=int, nargs='+', help='Train several seeds in sequence')
    parser.add_argument('--epochs', type=int, default=CFG.epochs)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'trained')
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--device', choices=DEVICE_CHOICES, default='auto')
    args = parser.parse_args()
    runs = args.seeds or [args.seed]
    if len(set(runs)) != len(runs):
        parser.error('Duplicate seeds')
    for seed in runs:
        train(seed, args.epochs, args.out_dir, args.data_dir, device=args.device)


if __name__ == '__main__':
    main()
