# Data Format

This framework works with any multi-agent 3D trajectory dataset sampled at a uniform interval (`dt = 0.1 s` by default, `20` history frames → `10` future frames).

## Expected Directory Layout

```text
data/dataset/
├── normalization.json          # Fitted strictly on train/
├── train/
│   ├── x.npy                   # (M_train, 20, N, 3) float32, metres
│   ├── y.npy                   # (M_train, 10, N, 3) float32, metres
│   └── features32_raw.npy      # Optional: (M_train, 20, N, 32) float32 (auto-computed if omitted)
├── val/
│   ├── x.npy
│   ├── y.npy
│   └── features32_raw.npy      # Optional
└── test/
    ├── x.npy
    ├── y.npy
    └── features32_raw.npy      # Optional
```

`N` is the number of UAVs in a window. The model itself is size-agnostic: you can train on one swarm size (e.g., `N = 3`) and evaluate zero-shot on larger or smaller swarms (e.g., `N = 4–20`). An optional `kind.npy` (`int64`, shape `(M,)`) may be included for tracking data sources.

## Preparing Your Own Data

Place pre-split raw trajectories (each `.npz` containing `xyz` of shape `(T, N, 3)` with `T >= 30`, in metres) under `raw/{train,val,test}/`, then run:

```bash
python scripts/prepare_data.py --input-dir raw --output-dir data/dataset
```

To verify the preprocessing pipeline without external data:

```bash
python scripts/prepare_data.py --synthetic-check
```

## Notes on `normalization.json`

`prepare_data.py` fits two entries strictly from the training split:

- `delta_y`: `mean` and `std` of future displacements `y - x[:, -1:]` (shape `(3,)`)
- `features32_clipped`: `clip_lower`, `clip_upper`, `mean`, and `std` of the 32 kinematic primitives (shape `(32,)`). Default clipping uses `mean ± 5 * std`; pass `--quantiles 0.005 0.995` for quantile clipping.

## Public UAV Swarm Datasets

This framework can be applied directly to public multi-UAV datasets such as:

- **Vásárhelyi Outdoor Swarm Flights** (real outdoor flocks with varying swarm sizes)
- **DPJAIT / AAU Indoor Motion-Capture Flights** (agile indoor multi-rotor trajectories)
- **Synthetic flocking simulators** (e.g., Couzin or Reynolds Boids models)

Please follow each dataset's original license and citation terms.
