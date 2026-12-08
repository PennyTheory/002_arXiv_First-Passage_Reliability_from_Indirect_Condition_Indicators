"""
Bayesian layers via mean-field Gaussian variational inference (Bayes-by-Backprop).

Weights w ~ q(w) = N(mu, softplus(rho)^2); prior p(w) = N(0, prior_sigma^2).
The reparameterization trick gives low-variance gradients; the analytic KL
between two Gaussians is accumulated for the ELBO.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _kl_gaussian(mu, sigma, prior_sigma):
    # KL( N(mu,sigma^2) || N(0,prior_sigma^2) ) summed over all elements
    var = sigma ** 2
    pvar = prior_sigma ** 2
    return 0.5 * torch.sum(
        (var + mu ** 2) / pvar - 1.0 + math.log(pvar) - 2.0 * torch.log(sigma)
    )


class _BayesBase(nn.Module):
    def __init__(self, prior_sigma: float):
        super().__init__()
        self.prior_sigma = prior_sigma
        self.kl = torch.zeros(())

    def _init(self, weight_shape, bias_shape, fan_in):
        std = 1.0 / math.sqrt(fan_in)
        self.w_mu = nn.Parameter(torch.empty(weight_shape).uniform_(-std, std))
        self.w_rho = nn.Parameter(torch.full(weight_shape, -5.0))   # small init sigma
        self.b_mu = nn.Parameter(torch.zeros(bias_shape))
        self.b_rho = nn.Parameter(torch.full(bias_shape, -5.0))

    def _sample(self):
        w_sigma = F.softplus(self.w_rho)
        b_sigma = F.softplus(self.b_rho)
        w = self.w_mu + w_sigma * torch.randn_like(w_sigma)
        b = self.b_mu + b_sigma * torch.randn_like(b_sigma)
        self.kl = (_kl_gaussian(self.w_mu, w_sigma, self.prior_sigma)
                   + _kl_gaussian(self.b_mu, b_sigma, self.prior_sigma))
        return w, b


class BayesLinear(_BayesBase):
    def __init__(self, in_features, out_features, prior_sigma=1.0):
        super().__init__(prior_sigma)
        self._init((out_features, in_features), (out_features,), in_features)

    def forward(self, x):
        w, b = self._sample()
        return F.linear(x, w, b)


class BayesConv1d(_BayesBase):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0,
                 prior_sigma=1.0):
        super().__init__(prior_sigma)
        self.stride, self.padding = stride, padding
        fan_in = in_ch * kernel_size
        self._init((out_ch, in_ch, kernel_size), (out_ch,), fan_in)

    def forward(self, x):
        w, b = self._sample()
        return F.conv1d(x, w, b, stride=self.stride, padding=self.padding)


def collect_kl(module: nn.Module) -> torch.Tensor:
    """Sum the KL term over all Bayesian layers in a module."""
    total = None
    for m in module.modules():
        if isinstance(m, _BayesBase):
            total = m.kl if total is None else total + m.kl
    if total is None:
        return torch.zeros((), device=next(module.parameters()).device)
    return total
