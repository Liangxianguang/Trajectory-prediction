"""Default hyperparameters and data paths for KDL-Net."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get('KDL_DATA_DIR', ROOT / 'data' / 'dataset'))
DEVICE_CHOICES = ('auto', 'cuda', 'cpu')
DT = 0.1
HISTORY, HORIZON = 20, 10
DEFAULT_EDGE_THRESHOLD = 5.0
SEEDS = (42, 43, 44)


@dataclass(frozen=True)
class Config:
    dim: int = 32
    layers: int = 3
    heads: int = 4
    dropout: float = 0.35
    attn_dropout: float = 0.30
    batch_size: int = 128
    epochs: int = 150
    lr: float = 1.5e-4
    weight_decay: float = 5e-4
    warmup_epochs: int = 5
    min_lr_ratio: float = 0.03
    init_scale: int = 1024
    gradient_clip: float = 1.0
    amp: bool = True
    TF: float = 0.0
    loss_weights: tuple = (0.90, 0.05, 0.05)


CFG = Config()
