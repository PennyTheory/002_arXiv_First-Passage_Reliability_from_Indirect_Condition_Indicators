"""
Bayesian state-space tracker: reconstruct a monotone STATE trajectory by
integrating predicted RATE increments, propagating uncertainty, and optionally
fusing sparse target-domain anchors as measurements (predict-update / Kalman).

State  W_n = W_{n-1} + delta_n
Predict:  m_n = m_{n-1} + mu_delta_n ;   P_n = P_{n-1} + s_n^2
Update (at anchor a, obs y_a, noise r^2):
          K = P/(P+r^2); m += K(y_a - m); P = (1-K)P
"""
from __future__ import annotations
import numpy as np


def integrate(delta_mean, delta_var, W0_mean, W0_var=0.0,
              anchors=None, meas_noise=2.0):
    """
    Parameters
    ----------
    delta_mean : (N,) predicted per-cut increments (delta[0] ~ 0)
    delta_var  : (N,) predicted per-cut increment variance (ale + epi)
    W0_mean    : known initial state
    anchors    : dict {index: measured_state} extra target measurements
    meas_noise : anchor measurement std r

    Returns
    -------
    m : (N,) posterior mean state trajectory
    P : (N,) posterior variance trajectory
    """
    N = len(delta_mean)
    anchors = anchors or {}
    r2 = float(meas_noise) ** 2
    m = np.zeros(N); P = np.zeros(N)
    m[0] = W0_mean; P[0] = W0_var
    if 0 in anchors:
        K = P[0] / (P[0] + r2)
        m[0] += K * (anchors[0] - m[0]); P[0] *= (1 - K)
    for n in range(1, N):
        m[n] = m[n - 1] + delta_mean[n]           # predict
        P[n] = P[n - 1] + delta_var[n]
        if n in anchors:                          # update
            K = P[n] / (P[n] + r2)
            m[n] = m[n] + K * (anchors[n] - m[n])
            P[n] = (1 - K) * P[n]
    return m, P


def calibrate_rate_scale(delta_mean, anchors, W0):
    """Identify a global multiplicative rate-scale correction from anchors.

    The cross-condition error is dominated by a systematic scale mismatch in the
    rate process model (Theorem 1). Using only the anchor labels, we fit a single
    factor s that matches predicted vs. true cumulative gaps between consecutive
    anchors (least squares through the origin). This is process-model system
    identification, not post-hoc level calibration, and it exploits the near
    perfect rank transfer of the rate model.
    """
    if not anchors:
        return delta_mean, 1.0
    idx = sorted(anchors.keys())
    prev_i, prev_w = 0, W0
    num = den = 0.0
    for a in idx:
        pred_gap = float(np.sum(delta_mean[prev_i + 1:a + 1]))
        true_gap = float(anchors[a] - prev_w)
        num += pred_gap * true_gap
        den += pred_gap * pred_gap
        prev_i, prev_w = a, anchors[a]
    s = num / den if den > 1e-9 else 1.0
    s = float(np.clip(s, 0.2, 5.0))
    return delta_mean * s, s


def select_anchors(delta_mean, W0_mean, k, strategy="stratified", seed=42):
    """Pick k anchor cut indices on the TARGET trajectory.

    'stratified' spreads anchors across the predicted wear range; 'index' uses
    common, model-independent temporal spacing and is the strict comparison
    protocol; 'random' and 'first' are ablation baselines. Index 0 (initial
    state) is always known and is NOT counted among the k anchors.
    """
    N = len(delta_mean)
    if k <= 0:
        return []
    pred_W = W0_mean + np.concatenate([[0.0], np.cumsum(delta_mean[1:])])
    idx_all = np.arange(1, N)
    if strategy == "index":
        return sorted(set(np.rint(np.linspace(1, N - 1, min(k, N - 1)))
                          .astype(int).tolist()))
    if strategy == "first":
        return list(idx_all[:k])
    if strategy == "random":
        rng = np.random.default_rng(seed)
        return sorted(rng.choice(idx_all, size=min(k, N - 1), replace=False).tolist())
    # stratified: even quantiles of predicted wear
    targets = np.linspace(pred_W[1], pred_W[-1], k)
    chosen = []
    for t in targets:
        j = int(np.argmin(np.abs(pred_W[idx_all] - t)))
        chosen.append(int(idx_all[j]))
    return sorted(set(chosen))
