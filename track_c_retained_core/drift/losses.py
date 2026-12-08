"""
DRIFT-Net training losses (torch).

L = lambda_rate * rate_NLL            (per-cut Gaussian NLL of the increment)
  + lambda_traj * trajectory_NLL      (Gaussian NLL of the integrated level)
  + lambda_mono * smoothness          (penalise rate roughness -> curb drift)
  + kl_weight   * KL / N              (ELBO complexity term, annealed)
"""
from __future__ import annotations
import math
import torch


def gaussian_nll(target, mu, sigma):
    sigma = sigma.clamp_min(1e-6)
    return (0.5 * torch.log(2 * math.pi * sigma ** 2)
            + 0.5 * ((target - mu) / sigma) ** 2).mean()


def integrate_torch(mu, sigma, W0):
    """Differentiable predict-only integration over the ordered sequence.

    pred_W[0] = W0 ; pred_W[n] = W0 + sum_{i=1..n} mu[i]
    pred_var[n] = sum_{i=1..n} sigma[i]^2
    """
    inc = mu.clone()
    inc[0] = 0.0
    pred_W = W0 + torch.cumsum(inc, dim=0)
    var = (sigma ** 2).clone()
    var[0] = 0.0
    pred_var = torch.cumsum(var, dim=0)
    return pred_W, pred_var.clamp_min(1e-8)


def smoothness(mu):
    if mu.numel() < 3:
        return mu.new_zeros(())
    d = mu[1:] - mu[:-1]
    return (d ** 2).mean()
