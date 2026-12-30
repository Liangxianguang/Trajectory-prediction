"""FP32 multitask objective and trajectory metrics in physical units."""
import numpy as np
import torch
from torch.nn import functional as F

from config import CFG
from model import flatten_agents


def multitask_loss(outputs, targets):
    p, v, a = (flatten_agents(x).float() for x in outputs)
    tp, tv, ta = (flatten_agents(x).float() for x in targets)
    with torch.autocast(device_type=p.device.type, enabled=False):
        position = F.smooth_l1_loss(p, tp)
        speed = torch.norm(v, dim=-1, keepdim=True) + 1e-8
        target_speed = torch.norm(tv, dim=-1, keepdim=True) + 1e-8
        cosine = torch.sum((v / speed) * (tv / target_speed), dim=-1)
        velocity = (1.0 - cosine.mean()) + F.mse_loss(speed, target_speed)
        acceleration = F.smooth_l1_loss(a, ta)
        wp, wv, wa = CFG.loss_weights
        total = wp * position + wv * velocity + wa * acceleration
    return total, position.detach(), velocity.detach(), acceleration.detach()


def metrics(pred, truth):
    if pred.shape != truth.shape or not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError('Expected matching finite trajectories')
    diff = pred - truth
    distance = np.linalg.norm(diff, axis=-1)
    mask = np.abs(truth) >= 0.1
    mape = float(np.abs(diff[mask] / truth[mask]).mean() * 100.) if mask.any() else float('nan')
    i, j = np.triu_indices(pred.shape[2], k=1)
    pair_pred = np.linalg.norm(pred[:, :, i] - pred[:, :, j], axis=-1)
    pair_truth = np.linalg.norm(truth[:, :, i] - truth[:, :, j], axis=-1)
    return dict(ADE=float(distance.mean()), FDE=float(distance[:, -1].mean()),
                RMSE=float(np.sqrt((diff ** 2).mean())),
                MAE_Z=float(np.abs(diff).mean(axis=(0, 1, 2))[2]),
                MAPE=mape, PairMAE=float(np.abs(pair_pred - pair_truth).mean()))
