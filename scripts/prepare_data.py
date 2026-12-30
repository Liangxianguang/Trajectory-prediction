"""Build primary windows from pre-split, metre-valued trajectories at 10 Hz."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, DATA_DIR, DT, HISTORY, HORIZON, ROOT
from features import raw_features

SPLITS = ('train', 'val', 'test')
LENGTH = HISTORY + HORIZON


def windows(folder, stride, first_id):
    blocks, records = [], []
    for path in sorted(folder.glob('*.npz')):
        with np.load(path, allow_pickle=False) as data:
            xyz = np.asarray(data['xyz'], dtype=np.float32)
            kind = data['kind'].item() if 'kind' in data else 0
        if (xyz.ndim != 3 or xyz.shape[2] != 3 or not xyz.shape[1] or len(xyz) < LENGTH
                or not np.isfinite(xyz).all() or kind not in (0, 1)):
            raise ValueError(f'{path}: expected finite xyz (T>=30,N,3) and scalar kind 0 or 1')
        if blocks and xyz.shape[1] != blocks[0].shape[2]:
            raise ValueError(f'{path}: use a consistent agent count across trajectories')
        starts = range(0, len(xyz) - LENGTH + 1, stride)
        blocks.append(np.lib.stride_tricks.sliding_window_view(
            xyz, LENGTH, axis=0)[::stride].transpose(0, 3, 1, 2))
        for start in starts:
            records.append(dict(id=first_id + len(records), kind=int(kind), split=folder.name,
                                trajectory=path.name, start=start * DT, include=True))
    if not blocks:
        raise ValueError(f'No .npz trajectories in {folder}')
    xyz = np.concatenate(blocks)
    x, y = xyz[:, :HISTORY], xyz[:, HISTORY:]
    raw = np.empty((*x.shape[:-1], CFG.dim), dtype=np.float32)
    for i in range(0, len(x), 256):
        raw[i:i+256] = raw_features(x[i:i+256])
    return dict(x=x, y=y, features32_raw=raw,
                ids=np.array([r['id'] for r in records], dtype=np.int64),
                kind=np.array([r['kind'] for r in records], dtype=np.int64)), records


def moments(values, bounds=None):
    # Accumulate in float64 in the same window order as the training statistics.
    total = np.zeros(values.shape[-1])
    squares = np.zeros_like(total)
    count = 0
    for i in range(0, len(values), 256):
        block = values[i:i+256]
        if bounds is not None:
            block = np.clip(block, *bounds).astype(np.float32)
        block = block.astype(np.float64).reshape(-1, len(total))
        total += block.sum(axis=0)
        squares += (block * block).sum(axis=0)
        count += len(block)
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 0))
    return dict(scope='train_only_this_source', count_per_dimension=count,
                mean=mean.tolist(), std=std.tolist())


def fit_stats(train, quantiles=None):
    delta = train['y'].astype(np.float64) - train['x'][:, -1:].astype(np.float64)
    raw = train['features32_raw']
    if quantiles is None:
        stats = moments(raw)
        mean, std = np.array(stats['mean']), np.array(stats['std'])
        limit = np.finfo(np.float32).max
        lo = np.where(std > 1e-8, mean - 5 * std, -limit)
        hi = np.where(std > 1e-8, mean + 5 * std, limit)
    else:
        lo, hi = np.quantile(raw.reshape(-1, CFG.dim), quantiles, axis=0)
    clipped = moments(raw, (lo, hi))
    clipped.update(clip_lower=lo.tolist(), clip_upper=hi.tolist())
    return dict(delta_y=moments(delta), features32_clipped=clipped)


def prepare(source, output, stride=1, quantiles=None):
    if output.exists():
        raise FileExistsError(f'Choose a fresh --output-dir for {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'primary'
        for split in SPLITS:
            arrays, rows = windows(source / split, stride, len(records))
            if split == 'train':
                agents = arrays['x'].shape[2]
            elif arrays['x'].shape[2] != agents:
                raise ValueError('Use a consistent agent count across splits')
            records.extend(rows)
            folder = stage / split
            folder.mkdir(parents=True)
            for key, values in arrays.items():
                np.save(folder / f'{key}.npy', values, allow_pickle=False)
            if split == 'train':
                stats = fit_stats(arrays, quantiles)
            del arrays
        for name, obj in [('normalization', stats), ('selection', dict(records=records))]:
            (stage / f'{name}.json').write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n',
                                                encoding='utf8')
        stage.rename(output)
    print(f'Prepared {len(records):,} windows across train, val and test')


def synthetic_check():
    from dataset import TrajectoryDataset

    with TemporaryDirectory(dir=ROOT) as tmp:
        root = Path(tmp)
        source, output = root / 'raw', root / 'dataset'
        t = np.arange(LENGTH + 2)[:, None, None] * DT
        offsets = np.eye(3)[None] * 2
        for i, split in enumerate(SPLITS):
            folder = source / split
            folder.mkdir(parents=True)
            xyz = offsets + np.concatenate([t, t**2, np.sin(t)], axis=2) + 10 * i
            np.savez(folder / 'flight.npz', xyz=xyz, kind=i % 2)
        prepare(source, output, quantiles=(0.01, 0.99))
        for i, split in enumerate(SPLITS):
            data = TrajectoryDataset(output, split)
            assert len(data) == 3 and (data.kind == i % 2).all()
            np.testing.assert_array_equal(raw_features(data.history), data.raw)
            assert all(np.isfinite(x).all() for x in data[0])
            assert data.stats['delta_y']['count_per_dimension'] == 90
            assert data.stats['features32_clipped']['count_per_dimension'] == 180
            np.testing.assert_allclose(data.history[1, -1], data.truth[0, 0])
        train = TrajectoryDataset(output, 'train')
        expected = np.quantile(train.raw.reshape(-1, CFG.dim), [0.01, 0.99], axis=0)
        stats = train.stats['features32_clipped']
        np.testing.assert_array_equal([stats['clip_lower'], stats['clip_upper']], expected)
        del train, data
    assert not root.exists()
    print('PASS synthetic preparation | 3 windows per split | train-only stats | cleanup')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--input-dir', type=Path, help='Root with train, val and test directories')
    inputs.add_argument('--synthetic-check', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--quantiles', nargs=2, type=float, metavar=('LOW', 'HIGH'),
                        help='Training quantiles in [0,1] instead of mean +/- 5 SD')
    args = parser.parse_args()
    if args.stride < 1:
        parser.error('--stride must be positive')
    if args.quantiles and not 0 <= args.quantiles[0] < args.quantiles[1] <= 1:
        parser.error('Expected 0 <= LOW < HIGH <= 1')
    if args.synthetic_check:
        synthetic_check()
    else:
        prepare(args.input_dir, args.output_dir, args.stride, args.quantiles)


if __name__ == '__main__':
    main()
