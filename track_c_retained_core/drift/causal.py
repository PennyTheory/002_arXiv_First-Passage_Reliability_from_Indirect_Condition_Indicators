"""Causal anchor protocols and positive local rate transport."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def prefix_anchor_indices(n, k=12, fraction=0.2):
    """Model-independent anchors spaced within an early calibration prefix."""
    if n < 2 or k <= 0:
        return []
    end = int(np.clip(round(float(fraction) * (n - 1)), 1, n - 1))
    return sorted(set(np.rint(np.linspace(1, end, min(k, end)))
                      .astype(int).tolist()))


def suffix_mask(n, anchors):
    """Evaluate only states strictly after the last available target anchor."""
    mask = np.zeros(n, dtype=bool)
    if anchors:
        mask[max(anchors) + 1:] = True
    elif n > 1:
        mask[1:] = True
    return mask


def source_unit_scale(sources, reference_span=100.0):
    """Fit one numerical state unit exclusively from source trajectories."""
    spans = [float(np.asarray(b["W"])[-1] - np.asarray(b["W"])[0])
             for b in sources]
    spans = np.asarray([s for s in spans if np.isfinite(s) and s > 0], float)
    if not len(spans):
        raise ValueError("Source trajectories have no positive state span")
    return float(reference_span / np.median(spans))


def scale_bundle(bundle, factor):
    """Copy a trajectory bundle while applying a pre-fitted state unit."""
    out = dict(bundle)
    out["W"] = np.asarray(bundle["W"], dtype=float) * float(factor)
    out["delta"] = np.asarray(bundle["delta"], dtype=float) * float(factor)
    out["W0"] = float(out["W"][0])
    out["state_unit_factor"] = float(factor)
    return out


def _hat_basis(u, knots):
    """Non-negative piecewise-linear partition-of-unity basis."""
    u = np.asarray(u, dtype=float)
    knots = np.asarray(knots, dtype=float)
    if len(knots) == 1:
        return np.ones((len(u), 1), dtype=float)
    clipped = np.clip(u, knots[0], knots[-1])
    basis = np.zeros((len(u), len(knots)), dtype=float)
    pos = np.searchsorted(knots, clipped, side="right") - 1
    pos = np.clip(pos, 0, len(knots) - 2)
    left, right = knots[pos], knots[pos + 1]
    weight = (clipped - left) / np.maximum(right - left, 1e-12)
    rows = np.arange(len(u))
    basis[rows, pos] = 1.0 - weight
    basis[rows, pos + 1] = weight
    return basis


def positive_rate_transport(rate, y, anchors, w0, *, n_basis=4,
                            prior_weight=0.1, smooth_weight=1.0,
                            min_scale=0.1, max_scale=10.0,
                            coordinate="log_rate"):
    """Fit a positive smooth local scale from causal anchor-interval integrals.

    The basis is defined over the observed prefix and clamped after the final
    anchor, so suffix rates use the last causally identified local scale. Because
    the basis and coefficients are non-negative, transported rates remain
    non-negative. The stacked least-squares problem is convex.
    """
    rate = np.maximum(np.asarray(rate, dtype=float), 0.0)
    y = np.asarray(y, dtype=float)
    anchors = sorted(int(a) for a in anchors)
    if not anchors:
        return rate.copy(), {"coefficients": np.ones(1), "scale": np.ones(len(rate))}

    if coordinate == "time":
        u = np.arange(len(rate), dtype=float) / max(1, len(rate) - 1)
        prefix = u[:anchors[-1] + 1]
        knots = np.linspace(prefix.min(), prefix.max(),
                            min(n_basis, len(anchors)))
    elif coordinate == "log_rate":
        positive = rate[1:anchors[-1] + 1]
        reference = float(np.median(positive[positive > 0])) \
            if np.any(positive > 0) else 1.0
        u = np.log1p(rate / max(reference, 1e-12))
        quantiles = np.linspace(0.0, 1.0, min(n_basis, len(anchors)))
        knots = np.unique(np.quantile(u[1:anchors[-1] + 1], quantiles))
        if len(knots) == 1:
            knots = np.asarray([knots[0]])
    else:
        raise ValueError(f"Unknown transport coordinate: {coordinate}")
    basis = _hat_basis(u, knots)

    rows, gaps = [], []
    previous_index, previous_state = 0, float(w0)
    for anchor in anchors:
        segment = slice(previous_index + 1, anchor + 1)
        rows.append(np.sum(rate[segment, None] * basis[segment], axis=0))
        gaps.append(float(y[anchor] - previous_state))
        previous_index, previous_state = anchor, float(y[anchor])
    design = np.asarray(rows, dtype=float)
    target = np.asarray(gaps, dtype=float)
    normalizer = max(float(np.mean(np.abs(target))), 1e-8)
    design /= normalizer
    target /= normalizer

    identity = np.eye(len(knots))
    difference = np.diff(identity, axis=0)
    augmented_x = [design, np.sqrt(prior_weight) * identity]
    augmented_y = [target, np.sqrt(prior_weight) * np.ones(len(knots))]
    if len(knots) > 1 and smooth_weight > 0:
        augmented_x.append(np.sqrt(smooth_weight) * difference)
        augmented_y.append(np.zeros(len(knots) - 1))
    solution = lsq_linear(np.vstack(augmented_x), np.concatenate(augmented_y),
                          bounds=(min_scale, max_scale), method="trf")
    coefficients = solution.x
    scale = basis @ coefficients
    transported = rate * scale
    return transported, {
        "coefficients": coefficients,
        "scale": scale,
        "knots": knots,
        "coordinate": coordinate,
        "cost": float(solution.cost),
        "optimality": float(solution.optimality),
        "success": bool(solution.success),
    }


def anchor_covariate_transport(rate, X, y, anchors, w0, *, blend=0.25,
                               ridge_alpha=50.0):
    """Adapt positive local rates using only prefix anchor intervals.

    Each observed interval supplies one average non-negative rate label. Those
    labels are expanded to the interval's current observations and fit with a
    strongly regularised ridge map. The geometric blend with the source rate
    is bounded by ``blend`` and is finally reconciled to every anchor by the
    positive transport solver. No suffix state labels enter this operation.
    """
    rate = np.maximum(np.asarray(rate, dtype=float), 0.0)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    anchors = sorted(int(a) for a in anchors)
    if not anchors or X.ndim != 2 or len(X) != len(rate):
        return rate.copy(), {"blend": 0.0, "fallback": True}
    rows, labels = [], []
    previous = 0
    for anchor in anchors:
        if anchor <= previous:
            continue
        segment = slice(previous + 1, anchor + 1)
        interval_rate = max(0.0, float(y[anchor] - y[previous]) /
                            float(anchor - previous))
        rows.append(X[segment])
        labels.append(np.full(anchor - previous, interval_rate))
        previous = anchor
    if not rows:
        return rate.copy(), {"blend": 0.0, "fallback": True}
    fit_x, fit_y = np.concatenate(rows), np.concatenate(labels)
    scaler = StandardScaler().fit(fit_x)
    model = Ridge(alpha=float(ridge_alpha)).fit(scaler.transform(fit_x), fit_y)
    adapted = np.maximum(model.predict(scaler.transform(X)), 0.0)
    blend = float(np.clip(blend, 0.0, 1.0))
    moved = np.exp((1.0 - blend) * np.log(rate + 1e-6) +
                   blend * np.log(adapted + 1e-6))
    moved[0] = 0.0
    moved, info = positive_rate_transport(
        moved, y, anchors, w0, coordinate="log_rate",
        n_basis=min(5, max(2, len(anchors))))
    info.update({"blend": blend, "ridge_alpha": float(ridge_alpha),
                 "fallback": False})
    return moved, info


def causal_anchor_controls(y, anchors):
    """Return label-only controls without access to future target states."""
    y = np.asarray(y, dtype=float)
    anchors = sorted(int(a) for a in anchors)
    known = np.asarray([0] + anchors, dtype=int)
    x = np.arange(len(y), dtype=float)
    hold = np.full(len(y), y[known[-1]], dtype=float)
    if len(known) >= 2:
        slope, intercept = np.polyfit(known, y[known], 1)
        linear = slope * x + intercept
        interval_slopes = np.diff(y[known]) / np.diff(known)
        recent_count = min(3, len(interval_slopes))
        recent_slope = max(0.0, float(np.median(interval_slopes[-recent_count:])))
        recent = y[known[-1]] + recent_slope * (x - known[-1])
        recent[:known[-1] + 1] = np.interp(
            x[:known[-1] + 1], known, y[known])
    else:
        linear = hold.copy()
        recent = hold.copy()
    if len(known) >= 3:
        pchip = PchipInterpolator(known, y[known], extrapolate=True)(x)
    else:
        pchip = linear.copy()
    return {"Hold-last": hold, "Linear-time extrapolation": linear,
            "Recent positive-rate extrapolation": recent,
            "PCHIP extrapolation": pchip}


def smoothing_controls(y, anchors):
    """Offline interpolation controls that may use anchors on both sides."""
    y = np.asarray(y, dtype=float)
    known = np.asarray([0] + sorted(int(a) for a in anchors), dtype=int)
    x = np.arange(len(y), dtype=float)
    linear = np.interp(x, known, y[known])
    pchip = PchipInterpolator(known, y[known], extrapolate=True)(x)
    return {"Linear interpolation": linear, "PCHIP interpolation": pchip}
