"""Generic sliding-window loader for multi-agent 3D UAV trajectories."""
import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from config import CFG, DT, HISTORY, HORIZON
from features import causal_sg_smooth, normalize, raw_features


def required(path, option='--data-dir'):
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Set {option} to the dataset root.')
    return path


def load_normalization(data_dir):
    return json.loads(required(Path(data_dir) / 'normalization.json').read_text('utf8'))


def _window_major(array):
    # Accept (M, T, N, C) or legacy (T, M, N, C) arrays transparently.
    if array.ndim != 4:
        raise ValueError(f'Expected 4D array, got {array.shape}')
    return array if array.shape[1] in (HISTORY, HORIZON) else array.transpose(1, 0, 2, 3)


class TrajectoryDataset(Dataset):
    """Loads pre-sliced (x, y, features32_raw) windows for any swarm size N."""

    def __init__(self, data_dir, split, sg_win=0):
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Unknown split: {split}')
        root = Path(data_dir)
        self.stats = load_normalization(root)
        split_dir = root / split

        self.history = _window_major(np.load(required(split_dir / 'x.npy'), mmap_mode='r'))
        self.truth = _window_major(np.load(required(split_dir / 'y.npy'), mmap_mode='r'))
        raw_path = split_dir / 'features32_raw.npy'
        if sg_win > 0:
            smooth = causal_sg_smooth(np.asarray(self.history, dtype=np.float32), win=sg_win)
            self.history = smooth
            self.raw = raw_features(smooth)
        elif raw_path.is_file():
            self.raw = _window_major(np.load(raw_path, mmap_mode='r'))
        else:
            self.raw = raw_features(np.asarray(self.history, dtype=np.float32))

        count = len(self.history)
        agents = self.history.shape[2]
        if (not count or not agents
                or self.history.shape != (count, HISTORY, agents, 3)
                or self.truth.shape != (count, HORIZON, agents, 3)
                or self.raw.shape != (count, HISTORY, agents, CFG.dim)):
            raise ValueError(f'Unexpected {split} shapes in {split_dir}')

        delta = self.stats['delta_y']
        self.mean = np.asarray(delta['mean'], np.float32)
        self.std = np.maximum(np.asarray(delta['std'], np.float32), 1e-8)

        kind_path = split_dir / 'kind.npy'
        self.kind = np.load(kind_path) if kind_path.is_file() else None

    def __len__(self):
        return len(self.history)

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        rows = np.asarray(indices, dtype=np.int64)
        x = np.asarray(self.history[rows], dtype=np.float32)
        y = np.asarray(self.truth[rows], dtype=np.float32)
        raw = np.asarray(self.raw[rows], dtype=np.float32)
        features = normalize(raw, self.stats['features32_clipped'])
        position = ((y - x[:, -1:]) - self.mean) / self.std
        vi, vo = np.diff(x, axis=1) / DT, np.diff(y, axis=1) / DT
        velocity = (np.concatenate([vo[:, :1], vo], axis=1) - vi[:, -1:]) / self.std
        vel = np.gradient(y, axis=1) / DT
        acc = np.gradient(vel, axis=1) / DT
        direction = vel / (np.linalg.norm(vel, axis=-1, keepdims=True) + 1e-8)
        tangent = np.sum(acc * direction, axis=-1, keepdims=True)
        normal = np.linalg.norm(acc - tangent * direction, axis=-1, keepdims=True)
        acceleration = np.concatenate([np.nan_to_num(tangent), np.nan_to_num(normal)], -1)
        return list(zip(features, x, position, velocity, acceleration, y))
