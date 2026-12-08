"""
Evaluation metrics: accuracy, cross-condition diagnostics, and UQ quality.
"""
from __future__ import annotations
import numpy as np
from scipy import stats


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
    return 1.0 - ss_res / ss_tot


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def pearson(y, p):
    return float(stats.pearsonr(y, p)[0])


def spearman(y, p):
    return float(stats.spearmanr(y, p)[0])


def slope_intercept(y, p):
    # regress true (y) on prediction (p): y ~ a*p + b
    a, b = np.polyfit(p, y, 1)
    return float(a), float(b)


def range_ratio(y, p):
    return float((p.max() - p.min()) / (y.max() - y.min() + 1e-12))


def picp(y, lo, hi):
    """Prediction Interval Coverage Probability."""
    y = np.asarray(y)
    return float(np.mean((y >= lo) & (y <= hi)))


def mpiw(lo, hi):
    """Mean Prediction Interval Width."""
    return float(np.mean(np.asarray(hi) - np.asarray(lo)))


def gaussian_nll(y, mu, sigma):
    y, mu, sigma = map(lambda a: np.asarray(a, float), (y, mu, sigma))
    sigma = np.clip(sigma, 1e-6, None)
    return float(np.mean(0.5 * np.log(2 * np.pi * sigma ** 2)
                         + 0.5 * ((y - mu) / sigma) ** 2))


def crps_gaussian(y, mu, sigma):
    """Closed-form CRPS for a Gaussian predictive distribution."""
    y, mu, sigma = map(lambda a: np.asarray(a, float), (y, mu, sigma))
    sigma = np.clip(sigma, 1e-6, None)
    z = (y - mu) / sigma
    return float(np.mean(sigma * (z * (2 * stats.norm.cdf(z) - 1)
                                  + 2 * stats.norm.pdf(z)
                                  - 1.0 / np.sqrt(np.pi))))


def all_metrics(y, p):
    """Point-prediction metric bundle incl. cross-condition diagnostics."""
    a, b = slope_intercept(y, p)
    return {
        "R2": r2(y, p), "MAE": mae(y, p), "RMSE": rmse(y, p),
        "Pearson": pearson(y, p), "Spearman": spearman(y, p),
        "Slope": a, "Intercept": b, "RangeRatio": range_ratio(y, p),
        "PearsonR2": pearson(y, p) ** 2, "SpearmanR2": spearman(y, p) ** 2,
    }
