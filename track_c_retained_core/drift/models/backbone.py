"""
Multi-scale Bayesian 1-D convolutional backbone.

Parallel Bayesian conv branches with kernel sizes spanning short transients to
long trends (3 ... 192). Outputs are concatenated along the channel axis, giving
a multi-resolution feature map (B, n_scales * conv_channels, L).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from drift.models.bayes_layers import BayesConv1d


class MultiScaleConvBackbone(nn.Module):
    def __init__(self, in_ch, kernels, conv_channels, prior_sigma=1.0,
                 dropout=0.3):
        super().__init__()
        self.branches = nn.ModuleList([
            BayesConv1d(in_ch, conv_channels, k, padding=k // 2,
                        prior_sigma=prior_sigma)
            for k in kernels
        ])
        self.out_channels = conv_channels * len(kernels)
        self.bn = nn.BatchNorm1d(self.out_channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                       # x: (B, in_ch, L)
        L = x.shape[-1]
        # even kernels with padding=k//2 yield L+1; crop all branches back to L
        feats = [F.leaky_relu(b(x), 0.1)[..., :L] for b in self.branches]
        h = torch.cat(feats, dim=1)             # (B, out_channels, L)
        h = self.drop(self.bn(h))
        return h
