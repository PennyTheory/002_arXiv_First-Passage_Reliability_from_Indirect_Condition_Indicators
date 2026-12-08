"""
Attention modules for DRIFT-Net.

ChannelAttention  : learns which *sensor/feature channel* drives the current wear
                    rate (squeeze-excitation style over channels). Physically:
                    AE / vibration dominate early micro-damage, force dominates
                    late macro-wear.
TemporalAttention : learns which *time positions* within a cut carry the rate
                    signal (spikes / transitions).
TransformerTemporal: multi-head self-attention variant (DRIFT-Net-T).

All expose `.last_channel` / `.last_temporal` buffers for interpretability plots.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )
        self.last = None

    def forward(self, x):                     # x: (B, C, L)
        avg = x.mean(dim=2)                    # (B, C)
        mx = x.amax(dim=2)                     # (B, C)
        w = torch.sigmoid(self.fc(avg) + self.fc(mx))   # (B, C)
        self.last = w.detach()
        return x * w.unsqueeze(-1)


class TemporalAttention(nn.Module):
    """Single-head additive attention over the time axis."""
    def __init__(self, channels: int):
        super().__init__()
        self.score = nn.Conv1d(channels, 1, kernel_size=1)
        self.last = None

    def forward(self, x):                     # x: (B, C, L)
        s = self.score(x)                     # (B, 1, L)
        a = torch.softmax(s, dim=2)           # (B, 1, L)
        self.last = a.detach().squeeze(1)     # (B, L)
        return x * a                          # reweight in time


class TransformerTemporal(nn.Module):
    """Multi-head self-attention over time (DRIFT-Net-T variant)."""
    def __init__(self, channels: int, n_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(channels, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(channels)
        self.last = None

    def forward(self, x):                     # x: (B, C, L)
        h = x.transpose(1, 2)                 # (B, L, C)
        out, attn_w = self.attn(h, h, h, need_weights=True,
                                average_attn_weights=True)
        h = self.norm(h + out)
        self.last = attn_w.detach()           # (B, L, L)
        return h.transpose(1, 2)              # (B, C, L)
