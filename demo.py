"""Quickstart inference demo on a synthetic curved swarm or custom .npy input."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import DEFAULT_EDGE_THRESHOLD, DEVICE_CHOICES, DT, HISTORY, HORIZON
from evaluate import fp32
from features import causal_sg_smooth, normalize, raw_features
from model import KDLNet, load_checkpoint, resolve_device


def synthetic_formation(agents):
    """Climbing circular turn at 3 m/s with a 2.5 m rigid formation grid."""
    t = np.arange(1 - HISTORY, 1) * DT
    side = int(np.ceil(np.sqrt(agents)))
    radius = max(12.0, 2.5 * side)
    angle = 3.0 * t / radius
    grid = np.column_stack(divmod(np.arange(agents), side))
    along, across = ((grid - grid.mean(axis=0)) * 2.5).T
    sin, cos = np.sin(angle[:, None]), np.cos(angle[:, None])
    x = (radius - across) * sin + along * cos
    y = radius - (radius - across) * cos + along * sin
    z = np.broadcast_to(8.0 + 0.4 * t[:, None], x.shape)
    return np.stack([x, y, z], axis=-1)[None].astype(np.float32)


def _identity_stats(dim):
    return dict(
        delta_y=dict(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0]),
        features32_clipped=dict(
            mean=[0.0] * dim, std=[1.0] * dim,
            clip_lower=[-1e6] * dim, clip_upper=[1e6] * dim,
        ),
    )


@torch.inference_mode()
def run_demo(history, ckpt=None, stats_path=None, edge_threshold=None, sg_win=0, device='auto'):
    device = resolve_device(device)
    fp32()
    history = np.asarray(history, dtype=np.float32)
    if history.ndim == 3:
        history = history[None]
    if history.ndim != 4 or history.shape[1] != HISTORY or history.shape[-1] != 3:
        raise ValueError('Expected XYZ array of shape (20, N, 3) or (B, 20, N, 3)')
    if edge_threshold is None:
        edge_threshold = DEFAULT_EDGE_THRESHOLD if history.shape[2] <= 3 else 25.0
    elif edge_threshold < 0:
        edge_threshold = None

    if sg_win > 0:
        history = causal_sg_smooth(history, win=sg_win)
    raw = raw_features(history)
    if stats_path is not None:
        stats = json.loads(Path(stats_path).read_text(encoding='utf8'))
    else:
        stats = _identity_stats(raw.shape[-1])
    features = normalize(raw, stats['features32_clipped'])

    if ckpt is not None:
        model = load_checkpoint(ckpt, device)
        mode = f'checkpoint ({Path(ckpt).name})'
    else:
        model = KDLNet().to(device).eval()
        mode = 'untrained init (architecture dry-run)'

    x = torch.from_numpy(history).to(device)
    f = torch.from_numpy(features).to(device)
    outputs, cross = model(f, x, return_attn=True, edge_threshold=edge_threshold)
    mean = torch.tensor(stats['delta_y']['mean'], device=device, dtype=x.dtype)
    std = torch.tensor(stats['delta_y']['std'], device=device, dtype=x.dtype).clamp_min(1e-8)
    pred = outputs[0] * std + mean + x[:, -1:]

    print(f'KDL-Net | {mode} | device={device} | params={sum(p.numel() for p in model.parameters()):,}')
    print(f'Input {history.shape} -> Pred {tuple(pred.shape)} | Cross-attn {tuple(cross.shape)} | '
          f'edge={edge_threshold} m | SG={sg_win}')
    slopes = torch.nn.functional.softplus(model.alibi_raw_slopes).tolist()
    print('Temporal recency slopes: ' + ' '.join(f'{s:.4f}' for s in slopes))
    return dict(history_xyz=history, pred_xyz=pred.cpu().numpy(), cross_attn=cross.cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agents', type=int, default=6, help='Swarm size for synthetic demo')
    parser.add_argument('--input', type=Path, help='Optional XYZ history (.npy, shape (20,N,3) or (B,20,N,3))')
    parser.add_argument('--ckpt', type=Path, help='Optional trained checkpoint (.pt)')
    parser.add_argument('--stats', type=Path, help='Optional normalization.json from prepare_data.py')
    parser.add_argument('--edge-threshold', type=float, help='Distance threshold in m (<0 for self-loop only)')
    parser.add_argument('--sg-win', type=int, default=0, help='Optional causal Savitzky-Golay window (e.g. 5)')
    parser.add_argument('--device', choices=DEVICE_CHOICES, default='auto')
    parser.add_argument('--output', type=Path, help='Optional output .npz path')
    args = parser.parse_args()
    if args.agents < 1:
        parser.error('--agents must be positive')
    history = np.load(args.input, allow_pickle=False) if args.input else synthetic_formation(args.agents)
    result = run_demo(history, args.ckpt, args.stats, args.edge_threshold, args.sg_win, args.device)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, **result)
        print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
