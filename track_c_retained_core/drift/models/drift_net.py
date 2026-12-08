"""
DRIFT-Net: Bayesian monotone increment network.

Given a cut's downsampled multi-sensor window S (B,7,L) and its physics feature
vector X (B,D), the network predicts the local state increment as a Gaussian:

    delta ~ N( mu_delta, sigma_delta^2 ),   mu_delta = softplus(head_mu) >= 0

The softplus enforces a non-decreasing reconstructed state as a hard structural
prior. The accumulated state is reconstructed by the state-space tracker.

variant='conv'  -> channel + single-head temporal attention (primary, DRIFT-Net)
variant='transformer' -> multi-head self-attention over time (DRIFT-Net-T)

An optional gradient-reversal domain head enforces rate-feature domain invariance.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from drift.models.backbone import MultiScaleConvBackbone
from drift.models.attention import (ChannelAttention, TemporalAttention,
                                    TransformerTemporal)
from drift.models.bayes_layers import BayesLinear, collect_kl


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lamb):
        ctx.lamb = lamb
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lamb * g, None


def grad_reverse(x, lamb=1.0):
    return GradReverse.apply(x, lamb)


class DRIFTNet(nn.Module):
    def __init__(self, n_channels=C.N_CHANNELS, feat_dim=105,
                 kernels=None, conv_channels=C.CONV_CHANNELS,
                 hidden=None, prior_sigma=C.PRIOR_SIGMA, dropout=C.DROPOUT,
                 variant="conv", n_domains=0,
                 use_multiscale=True, use_channel_attn=True,
                 use_temporal_attn=True, use_bayes_head=True,
                 use_physics=True):
        super().__init__()
        kernels = kernels or C.MULTISCALE_KERNELS
        hidden = hidden or C.HIDDEN_DIMS
        self.variant = variant
        self.use_physics = use_physics
        self.use_channel_attn = use_channel_attn
        self.use_temporal_attn = use_temporal_attn
        self.use_bayes_head = use_bayes_head

        if not use_multiscale:
            kernels = [kernels[len(kernels) // 2]]     # single mid-scale kernel

        self.backbone = MultiScaleConvBackbone(
            n_channels, kernels, conv_channels, prior_sigma, dropout)
        cdim = self.backbone.out_channels

        self.chan_attn = ChannelAttention(cdim, C.ATTN_REDUCTION) \
            if use_channel_attn else None
        if use_temporal_attn:
            self.temp_attn = (TransformerTemporal(cdim, 4)
                              if variant == "transformer"
                              else TemporalAttention(cdim))
        else:
            self.temp_attn = None

        head_in = cdim + (feat_dim if use_physics else 0)
        Lin = (lambda i, o: BayesLinear(i, o, prior_sigma)) if use_bayes_head \
            else (lambda i, o: nn.Linear(i, o))
        dims = [head_in] + list(hidden)
        layers = []
        for i in range(len(dims) - 1):
            layers += [Lin(dims[i], dims[i + 1]), nn.LeakyReLU(0.1),
                       nn.Dropout(dropout)]
        self.head = nn.Sequential(*layers)
        self.out = Lin(hidden[-1], 2)          # (mu_raw, log_sigma)

        # optional domain classifier (adversarial invariance)
        self.domain_head = None
        if n_domains > 0:
            self.domain_head = nn.Sequential(
                nn.Linear(head_in, 32), nn.ReLU(inplace=True),
                nn.Linear(32, n_domains))

    def _embed(self, S, X):
        h = self.backbone(S)                   # (B, cdim, L)
        if h.shape[-1] > C.POOL_LEN:           # reduce temporal length for attention
            h = F.adaptive_avg_pool1d(h, C.POOL_LEN)
        if self.chan_attn is not None:
            h = self.chan_attn(h)
        if self.temp_attn is not None:
            h = self.temp_attn(h)
        h = h.mean(dim=2)                      # global average pool -> (B, cdim)
        if self.use_physics:
            h = torch.cat([h, X], dim=1)
        return h

    def forward(self, S, X, domain_lambda=0.0):
        emb = self._embed(S, X)
        z = self.head(emb)
        o = self.out(z)
        mu = F.softplus(o[:, 0])                          # >= 0 (monotone)
        sigma = F.softplus(o[:, 1]) + C.SIGMA_FLOOR
        dom_logits = None
        if self.domain_head is not None and domain_lambda > 0:
            dom_logits = self.domain_head(grad_reverse(emb, domain_lambda))
        return mu, sigma, dom_logits

    def kl(self):
        return collect_kl(self)

    @torch.no_grad()
    def predict_rate_samples(self, S, X, n_samples=C.MC_SAMPLES):
        """Return MC weight samples of rate means and aleatoric variances."""
        self.to(S.device)                     # ensure model co-located with data
        self.train()                          # keep dropout + weight sampling on
        mus, sig2 = [], []
        for _ in range(n_samples):
            mu, sigma, _ = self.forward(S, X)
            mus.append(mu)
            sig2.append(sigma ** 2)
        mus = torch.stack(mus, 0)             # (S, B)
        sig2 = torch.stack(sig2, 0)
        return mus.cpu().numpy(), sig2.cpu().numpy()

    @torch.no_grad()
    def predict_rate(self, S, X, n_samples=C.MC_SAMPLES):
        """Monte-Carlo rate prediction.

        Returns per-cut: mean increment, aleatoric var, epistemic var.
        """
        mus_np, sig2_np = self.predict_rate_samples(S, X, n_samples)
        mus = torch.from_numpy(mus_np)
        sig2 = torch.from_numpy(sig2_np)
        delta_mean = mus.mean(0)
        ale_var = sig2.mean(0)               # aleatoric
        epi_var = mus.var(0, unbiased=False)  # epistemic
        return delta_mean.numpy(), ale_var.numpy(), epi_var.numpy()
