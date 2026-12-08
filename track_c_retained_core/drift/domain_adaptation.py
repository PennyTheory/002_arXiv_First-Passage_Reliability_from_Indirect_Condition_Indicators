"""Strong unsupervised domain-adaptation baselines for level regression.

DANN and Deep CORAL use labeled source physics features and unlabeled target
physics features. Target labels are touched only later by the common anchor
calibration/evaluation protocol.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler


class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.weight * grad, None


class AdaptRegressor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.ReLU())
        self.regressor = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.domain = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        z = self.encoder(x)
        return self.regressor(z).squeeze(-1), z


def _coral(source, target):
    """Deep CORAL mean/covariance discrepancy."""
    ms, mt = source.mean(0), target.mean(0)
    sc, tc = source - ms, target - mt
    cs = sc.T @ sc / max(1, len(source) - 1)
    ct = tc.T @ tc / max(1, len(target) - 1)
    d = source.shape[1]
    return (ms - mt).square().mean() + (cs - ct).square().sum() / (4.0 * d * d)


def fit_predict(source, target, *, method="dann", seed=42, epochs=500,
                adapt_weight=0.2, lr=1e-3, adapt_X=None):
    """Fit DANN or Deep CORAL and return target level predictions."""
    if method not in {"dann", "coral", "source"}:
        raise ValueError(f"Unknown adaptation method: {method}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    scaler = StandardScaler().fit(source["X"])
    xs = torch.tensor(scaler.transform(source["X"]), dtype=torch.float32, device=dev)
    xt_predict = torch.tensor(scaler.transform(target["X"]),
                              dtype=torch.float32, device=dev)
    target_adaptation_x = target["X"] if adapt_X is None else adapt_X
    xt = torch.tensor(scaler.transform(target_adaptation_x),
                      dtype=torch.float32, device=dev)
    y_mean, y_std = float(np.mean(source["W"])), float(np.std(source["W"]) + 1e-8)
    ys = torch.tensor((source["W"] - y_mean) / y_std,
                      dtype=torch.float32, device=dev)
    net = AdaptRegressor(xs.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        net.train()
        opt.zero_grad()
        ps, zs = net(xs)
        _, zt = net(xt)
        regression = F.mse_loss(ps, ys)
        progress = epoch / max(1, epochs - 1)
        weight = adapt_weight * (2.0 / (1.0 + np.exp(-10 * progress)) - 1.0)
        if method == "dann":
            z = torch.cat([zs, zt], 0)
            labels = torch.cat([
                torch.zeros(len(zs), dtype=torch.long, device=dev),
                torch.ones(len(zt), dtype=torch.long, device=dev)], 0)
            logits = net.domain(_Reverse.apply(z, weight))
            adaptation = F.cross_entropy(logits, labels)
            loss = regression + adaptation
        elif method == "coral":
            adaptation = _coral(zs, zt)
            loss = regression + weight * adaptation
        else:
            loss = regression
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
    net.eval()
    with torch.no_grad():
        pred, _ = net(xt_predict)
    return pred.cpu().numpy() * y_std + y_mean
