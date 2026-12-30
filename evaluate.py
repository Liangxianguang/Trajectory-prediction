"""Evaluate trained KDL-Net checkpoint(s) on any prepared dataset split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import CFG, DATA_DIR, DEFAULT_EDGE_THRESHOLD, DEVICE_CHOICES
from dataset import TrajectoryDataset, required
from features import normalize
from losses import metrics
from model import load_checkpoint, resolve_device


def fp32():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.inference_mode()
def predict(model, history, features, mean, std, edge_threshold):
    bs = CFG.batch_size if history.shape[2] <= 10 else max(1, CFG.batch_size // 2)
    ft = torch.as_tensor(features, device=mean.device, dtype=torch.float32)
    ht = torch.as_tensor(history, device=mean.device, dtype=torch.float32)
    preds = []
    for start in range(0, len(ht), bs):
        x = ht[start:start + bs]
        delta = model(ft[start:start + bs], x, edge_threshold=edge_threshold)[0]
        preds.append((delta * std + mean + x[:, -1:]).cpu().numpy())
    out = np.concatenate(preds)
    if not np.isfinite(out).all():
        raise ValueError('Non-finite predictions')
    return out


def summarize(runs):
    summary = {}
    for key in runs[0]['metrics']:
        values = np.array([r['metrics'][key] for r in runs], dtype=np.float64)
        summary[key] = dict(mean=float(values.mean()),
                            sd=float(values.std(ddof=1)) if len(values) > 1 else None)
    return summary


def evaluate(ckpts, data_dir=DATA_DIR, split='test', edge_threshold=DEFAULT_EDGE_THRESHOLD,
             sg_win=0, device='auto'):
    device = resolve_device(device)
    fp32()
    ds = TrajectoryDataset(data_dir, split, sg_win=sg_win)
    history = np.array(ds.history, dtype=np.float32, copy=not ds.history.flags.writeable)
    truth = np.array(ds.truth, dtype=np.float32, copy=not ds.truth.flags.writeable)
    raw = np.array(ds.raw, dtype=np.float32, copy=not ds.raw.flags.writeable)
    features = normalize(raw, ds.stats['features32_clipped'])
    mean = torch.tensor(ds.mean, device=device, dtype=torch.float32)
    std = torch.tensor(ds.std, device=device, dtype=torch.float32)
    runs = []
    for path in ckpts:
        path = required(Path(path), '--ckpts')
        model = load_checkpoint(path, device)
        pred = predict(model, history, features, mean, std, edge_threshold)
        scores = metrics(pred, truth)
        runs.append(dict(checkpoint=str(path), metrics=scores))
        print(f'{path.name} | ADE {scores["ADE"]:.5f} | FDE {scores["FDE"]:.5f} | '
              f'PairMAE {scores["PairMAE"]:.5f}', flush=True)
    summary = summarize(runs)
    print(f'Split: {split} ({len(ds):,} windows, N={history.shape[2]}) | '
          f'edge={edge_threshold} m | SG={sg_win}')
    parts = []
    for k, v in summary.items():
        s = f'{k} {v["mean"]:.5f}'
        if v['sd'] is not None:
            s += f'+/-{v["sd"]:.5f}'
        parts.append(s)
    print(' | '.join(parts))
    return dict(split=split, windows=len(ds), agents=int(history.shape[2]),
                edge_threshold=edge_threshold, sg_win=sg_win, runs=runs, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpts', type=Path, nargs='+', required=True,
                        help='One or more trained .pt checkpoint files')
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    parser.add_argument('--edge-threshold', type=float, default=DEFAULT_EDGE_THRESHOLD,
                        help='Distance threshold in metres (pass negative for self-loop only)')
    parser.add_argument('--sg-win', type=int, default=0,
                        help='Optional causal Savitzky-Golay window (0 disables, e.g. 5)')
    parser.add_argument('--device', choices=DEVICE_CHOICES, default='auto')
    parser.add_argument('--save-json', type=Path)
    args = parser.parse_args()
    edge = None if args.edge_threshold < 0 else args.edge_threshold
    result = evaluate(args.ckpts, args.data_dir, args.split, edge, args.sg_win, args.device)
    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
