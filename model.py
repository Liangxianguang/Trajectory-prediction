"""KDL-Net. Window tensors use (batch, time, agents, channels)."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from config import CFG, DEFAULT_EDGE_THRESHOLD, HISTORY, HORIZON

_USE_MODEL_THRESHOLD = object()


def flatten_agents(x):
    b, t, a, c = x.shape
    return x.permute(0, 2, 1, 3).contiguous().view(b * a, t, c)


class GraphAttentionHead(nn.Module):
    def __init__(self, dim, width, dropout):
        super().__init__()
        self.fc = nn.Linear(dim, width)
        self.attn_fc = nn.Linear(2 * width, 1)
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, nodes, mask):
        h = self.fc(nodes)
        a = h.size(1)
        pairs = torch.cat([h.unsqueeze(2).expand(-1, -1, a, -1),
                           h.unsqueeze(1).expand(-1, a, -1, -1)], dim=-1)
        logits = self.leaky_relu(self.attn_fc(pairs).squeeze(-1)).float()
        weights = torch.softmax(logits.masked_fill(~mask, float('-inf')), dim=-1)
        return torch.matmul(self.dropout(weights).to(h.dtype), h), weights


class MultiHeadGraphAttention(nn.Module):
    def __init__(self, dim, width, num_heads, dropout):
        super().__init__()
        self.heads = nn.ModuleList(GraphAttentionHead(dim, width, dropout)
                                   for _ in range(num_heads))
        self.fc_out = nn.Linear(num_heads * width, width)

    def forward(self, features, positions, edge_threshold, return_attn=False):
        b, t, a, c = features.shape
        nodes = features.reshape(b * t, a, c)
        xyz = positions.reshape(b * t, a, 3).float()
        mask = torch.eye(a, device=nodes.device, dtype=torch.bool).unsqueeze(0)
        if edge_threshold is not None:
            distance = torch.linalg.vector_norm(xyz.unsqueeze(2) - xyz.unsqueeze(1), dim=-1)
            mask = (distance < edge_threshold) | mask
        outputs, weights = zip(*(head(nodes, mask) for head in self.heads))
        out = self.fc_out(torch.cat(outputs, dim=-1)).reshape(b, t, a, -1)
        if return_attn:
            return out, torch.stack(weights, dim=1).reshape(b, t, -1, a, a)
        return out


class KDLNet(nn.Module):
    def __init__(self, edge_threshold=DEFAULT_EDGE_THRESHOLD):
        super().__init__()
        self.edge_threshold = edge_threshold
        self.dim = CFG.dim
        self.layers = CFG.layers
        self.num_heads = CFG.heads
        width = 256
        self.gnn = MultiHeadGraphAttention(self.dim, 64, self.num_heads, CFG.dropout)
        self.projection = nn.Sequential(nn.Linear(self.dim + 64, 128), nn.ReLU(),
                                        nn.Dropout(CFG.dropout))
        self.encoder = nn.GRU(128, 128, self.layers, batch_first=True,
                              bidirectional=True, dropout=CFG.dropout)
        self.pos_enc = nn.Parameter(torch.randn(1, HISTORY, width) * 0.02)
        self.enc_norm1 = nn.LayerNorm(width)
        self.enc_attn_drop = nn.Dropout(CFG.attn_dropout)
        self.encoder_attention = nn.MultiheadAttention(
            width, self.num_heads, dropout=CFG.attn_dropout, batch_first=True)
        self.enc_out_norm = nn.LayerNorm(width)
        self.cross_q_norm = nn.LayerNorm(width)
        self.cross_kv_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(
            width, self.num_heads, dropout=CFG.attn_dropout, batch_first=True)
        self.cross_attn_drop = nn.Dropout(CFG.attn_dropout)
        self.attention_norm = nn.LayerNorm(width)
        self.context_proj = nn.Sequential(nn.Linear(width * 2, width),
                                          nn.LayerNorm(width), nn.GELU())
        self.anchor_gate = nn.Parameter(torch.zeros(width))
        slopes = [0.50, 0.20, 0.08, 0.02]
        self.alibi_raw_slopes = nn.Parameter(torch.tensor(
            [math.log(math.exp(s) - 1.0) for s in slopes], dtype=torch.float32))
        self.register_buffer('hist_dist', torch.arange(HISTORY - 1, -1, -1,
                             dtype=torch.float32).view(1, 1, HISTORY), persistent=False)
        self.decoder_input = nn.Linear(width + 3, width)
        self.decoder = nn.GRU(width, width, self.layers, batch_first=True, dropout=CFG.dropout)
        self.position_head = nn.Linear(width, 3)
        self.velocity_head = nn.Linear(width, 3)
        self.acceleration_head = nn.Linear(width, 2)

    def _build_cross_mask(self, batch_agents, dtype):
        slopes = F.softplus(self.alibi_raw_slopes).to(dtype=dtype)
        bias = -slopes.view(self.num_heads, 1, 1) * self.hist_dist.to(dtype=dtype)
        return bias.unsqueeze(0).expand(batch_agents, -1, -1, -1).reshape(
            batch_agents * self.num_heads, 1, HISTORY)

    def forward(self, features, history_xyz, teacher_forcing_ratio=CFG.TF,
                return_attn=False, *, edge_threshold=_USE_MODEL_THRESHOLD):
        if teacher_forcing_ratio != 0:
            raise ValueError('KDL-Net requires TF=0')
        b, t, a, c = features.shape
        if (t, c) != (HISTORY, self.dim) or history_xyz.shape != (b, t, a, 3):
            raise ValueError(f'Invalid shapes {features.shape}, {history_xyz.shape}')
        if edge_threshold is _USE_MODEL_THRESHOLD:
            edge_threshold = self.edge_threshold
        graph = self.gnn(features, history_xyz, edge_threshold)
        inputs = torch.cat([flatten_agents(features), flatten_agents(graph)], dim=-1)
        enc_raw, h = self.encoder(self.projection(inputs))
        h = h.reshape(self.layers, 2, b * a, 128).permute(0, 2, 1, 3).reshape(
            self.layers, b * a, 256)

        enc_in = self.enc_norm1(enc_raw + self.pos_enc)
        sa, _ = self.encoder_attention(enc_in, enc_in, enc_in, need_weights=False)
        enc = self.enc_out_norm(enc_raw + self.enc_attn_drop(sa))
        fused = self.context_proj(torch.cat([h[-1], enc[:, -1]], dim=-1))
        gate = torch.sigmoid(self.anchor_gate)
        context = gate * enc_raw[:, -1] + (1.0 - gate) * fused
        kv = self.cross_kv_norm(enc)
        mask = self._build_cross_mask(b * a, kv.dtype)

        previous = features.new_zeros((b * a, 3))
        outputs = [[], [], []]
        cross_weights = []
        for _ in range(HORIZON):
            dec_in = self.decoder_input(torch.cat([context, previous], dim=-1)).unsqueeze(1)
            state, h = self.decoder(dec_in, h)
            state = state[:, 0]
            q = self.cross_q_norm(state).unsqueeze(1)
            attn, weights = self.cross_attention(q, kv, kv, attn_mask=mask,
                                                 need_weights=return_attn,
                                                 average_attn_weights=False)
            if return_attn:
                cross_weights.append(weights.squeeze(2).detach())
            state = self.attention_norm(state + self.cross_attn_drop(attn[:, 0]))
            previous = self.position_head(state)
            outputs[0].append(previous)
            outputs[1].append(self.velocity_head(state))
            outputs[2].append(self.acceleration_head(state))

        preds = tuple(torch.stack(values, 1).reshape(b, a, HORIZON, -1)
                      .permute(0, 2, 1, 3).contiguous() for values in outputs)
        if return_attn:
            return preds, torch.stack(cross_weights, dim=1).reshape(
                b, a, HORIZON, self.num_heads, HISTORY)
        return preds


def resolve_device(device):
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use --device cpu or install a CUDA build of PyTorch.')
    return device


def load_checkpoint(path, device='cuda'):
    device = resolve_device(device)
    payload = torch.load(path, map_location=device, weights_only=True)
    state = payload.get('state_dict', payload.get('model', payload))
    model = KDLNet()
    model.load_state_dict(state, strict=True)
    return model.to(device=device, dtype=torch.float32).eval()
