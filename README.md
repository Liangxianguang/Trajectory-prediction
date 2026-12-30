# KDL-Net

**A Kinematic-Driven Bidirectional Gated Dynamic Graph Recurrent Framework for Multi-UAV Swarm Trajectory Prediction**

[中文说明](README_zh.md) · [Data Format](data/README.md) · [MIT License](LICENSE)

KDL-Net is a compact, self-contained PyTorch framework for short-horizon 3D trajectory prediction in maneuvering multi-agent UAV swarms. Given 20 history frames at 10 Hz (`2.0 s`), it predicts the next 10 frames (`1.0 s`) jointly for all agents in a swarm using kinematic motion primitives, distance-gated multi-head graph attention, and a temporally aligned bidirectional recurrent-attention encoder.

## Where This Framework Applies

- **Short-horizon 3D swarm prediction** (`10 Hz`, `2.0 s` history → `1.0 s` future), e.g., tracking, collision avoidance, formation control, and terminal interception support.
- **Maneuvering multi-rotor / UAV formations** where velocity, curvature, normal acceleration, and jerk carry stronger predictive cues than raw XYZ coordinates alone.
- **Variable swarm sizes**: the distance-gated graph attention module is permutation-equivariant and size-agnostic — a model trained on small teams (e.g., `N = 3`) transfers directly to larger swarms (e.g., `N = 6–20+`) by adjusting `--edge-threshold`.
- **Noisy sensor observations**: includes an optional zero-training causal Savitzky–Golay right-edge pre-smoother (`--sg-win 5`) to suppress high-frequency differentiation noise without leaking future frames.

> **Out of scope:** long-horizon multi-second intent forecasting (unpredictable high-G maneuvers), single-frame state estimation, or non-uniformly sampled trajectories without resampling first.

## Architecture Overview

```text
History XYZ (B, 20, N, 3)  [optional causal SG pre-smoothing]
        │
        ▼
32-D Kinematic Motion Primitives (v, a_t, a_n, ω, jerk, Δx, κ, dκ/dt)
        │
        ▼
4-Head Distance-Gated Multi-Head Graph Attention (MHGA)
        │   (frame-wise spatial interaction; radius d_th or self-loop only)
        ▼
3-Layer BiGRU  +  Pre-LN Residual MHSA  +  t=20 Gated Anchor
        │
        ▼
3-Layer GRU Decoder  +  4-Head Pre-LN Cross-Attention (with learnable temporal recency bias)
        │   (strictly closed-loop autoregressive rollout, TF = 0)
        ▼
Multi-Task Heads:  ΔPosition (0.90)  +  Velocity (0.05)  +  Acceleration (0.05)
        │
        ▼
Predicted Future XYZ (B, 10, N, 3)
```

## Repository Structure

```text
.
├── config.py               # Default hyperparameters and paths (supports KDL_DATA_DIR)
├── features.py             # 32-D kinematic primitives, normalization, causal SG smoother
├── model.py                # Self-contained KDL-Net (MHGA + BiGRU-MHSA + GRU decoder)
├── losses.py               # Multi-task kinematic loss & ADE/FDE/RMSE/MAE_Z/MAPE/PairMAE
├── dataset.py              # Generic sliding-window dataset loader (any swarm size N)
├── demo.py                 # Zero-data architecture & inference quickstart (CPU/CUDA)
├── train.py                # Clean training loop (AdamW, warmup+cosine, AMP, TF=0)
├── evaluate.py             # FP32 evaluation on any prepared split & checkpoint(s)
├── scripts/
│   └── prepare_data.py     # Convert raw (T, N, 3) trajectories to training windows
├── data/
│   └── README.md           # Dataset schema and public dataset pointers
├── requirements.txt
└── LICENSE
```

## Installation

Python 3.10+ recommended (Linux or Windows, CUDA or CPU):

```bash
conda create -n kdl-net python=3.11 -y
conda activate kdl-net
pip install -r requirements.txt
```

To target a specific CUDA build of PyTorch, install `torch` from the [official PyTorch instructions](https://pytorch.org/get-started/locally/) first.

## Quickstart (No Dataset Required)

Run an immediate dry-run on a synthetic curved 3D formation to verify your environment and inspect input/output/attention shapes:

```bash
python demo.py --agents 6
python demo.py --agents 6 --sg-win 5 --device cpu
```

After training your own model, run real inference on any `.npy` trajectory `(20, N, 3)` or `(B, 20, N, 3)`:

```bash
python demo.py --input history.npy \
  --ckpt trained/seed_42/best.pt \
  --stats data/dataset/normalization.json \
  --edge-threshold 25.0 \
  --output forecast.npz
```

## Data Preparation

See [data/README.md](data/README.md) for the exact format. From pre-split raw `.npz` trajectories (`xyz` shape `(T, N, 3)` in metres at `10 Hz`):

```bash
# Optional pipeline check using synthetic temp data
python scripts/prepare_data.py --synthetic-check

# Prepare your dataset
python scripts/prepare_data.py --input-dir raw --output-dir data/dataset
```

## Training & Evaluation

Training automatically uses CUDA AMP when a GPU is available and falls back cleanly to FP32 on CPU (`--device auto|cuda|cpu`).

```bash
# Train a single seed or multiple seeds
python train.py --data-dir data/dataset --seeds 42 43 44 --epochs 150 --out-dir trained

# Evaluate on test split (supports multiple checkpoints for mean ± SD)
python evaluate.py --data-dir data/dataset --ckpts trained/seed_42/best.pt --edge-threshold 5.0

# Evaluate zero-shot with a larger interaction radius or self-loop only (<0)
python evaluate.py --data-dir data/new_swarm --ckpts trained/seed_42/best.pt --edge-threshold 25.0
python evaluate.py --data-dir data/new_swarm --ckpts trained/seed_42/best.pt --edge-threshold -1

# Enable optional causal Savitzky-Golay pre-smoothing on noisy measurements
python evaluate.py --data-dir data/noisy_test --ckpts trained/seed_42/best.pt --sg-win 5
```

You may also set `KDL_DATA_DIR=/path/to/dataset` instead of passing `--data-dir`.

## Key Design Notes

- **Distance-gated graph (`edge_threshold`)**: set to match the interaction scale of your scenario (e.g., `5 m` for compact indoor teams, `25 m` for open outdoor swarms, or `< 0` for no-graph self-loop ablation).
- **Closed-loop decoding (`TF = 0`)**: eliminates train–test exposure bias over short autoregressive horizons.
- **Temporal alignment & recency bias**: anchors the decoder context at the latest frame (`t = 20`) and equips the 4 cross-attention heads with learnable negative temporal lag slopes, allowing heads to adapt automatically across short and long history horizons.
- **Data-dependent results**: absolute error scales vary strongly with sensor noise, maneuver intensity, sampling rate, and swarm density; evaluate on your target domain rather than assuming fixed numbers across datasets.

## Citation

If you find this framework useful in your research, please cite:

```bibtex
@article{kdlnet2026,
  title   = {KDL-Net: A Kinematic-Driven Bidirectional Gated Dynamic Graph Recurrent Network for UAV Swarm Trajectory Prediction},
  author  = {Author Name(s)},
  journal = {IEEE Transactions on Industrial Informatics},
  year    = {2026},
  note    = {Manuscript under review}
}
```

## License

Released under the [MIT License](LICENSE).
