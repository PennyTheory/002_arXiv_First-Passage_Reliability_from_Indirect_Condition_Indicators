"""Anchor-conditioned positive aggregation of candidate rate dynamics."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def recent_anchor_rate(y, anchors, n, recent_intervals=3):
    """Innovation-consistent prefix expert with a recent-rate suffix.

    Observed prefix intervals are backfilled by their measured average rate. This
    exactly reconciles the expert with every available anchor; after the final
    anchor it holds the median of the most recent interval rates.
    """
    y = np.asarray(y, float)
    known = np.asarray([0] + sorted(set(int(a) for a in anchors)), int)
    slopes = np.diff(y[known]) / np.diff(known)
    count = min(int(recent_intervals), len(slopes))
    value = max(0.0, float(np.median(slopes[-count:])))
    rate = np.full(int(n), value, float)
    for left, right, slope in zip(known[:-1], known[1:], slopes):
        rate[left + 1:right + 1] = max(0.0, float(slope))
    rate[0] = 0.0
    return rate


def anchor_conditioned_expert_rate(expert_rates, y, anchors, w0, *,
                                   prior_weight=0.1, prior=None):
    """Fit a convex combination of positive, anchor-normalized rate experts.

    Each expert is first assigned the single causal scale that reconciles its
    cumulative rate with the final prefix anchor. Convex weights then minimize all
    cumulative prefix-anchor innovations with an optional validation-selected
    quadratic prior. The suffix is never labelled.
    """
    rates = np.maximum(np.asarray(expert_rates, float), 0.0)
    if rates.ndim != 2:
        raise ValueError("expert_rates must have shape (n_experts, n_steps)")
    y = np.asarray(y, float)
    anchors = sorted(set(int(a) for a in anchors))
    if not anchors:
        raise ValueError("At least one anchor is required")
    last = anchors[-1]
    target_span = max(0.0, float(y[last] - w0))
    prefix_mass = np.sum(rates[:, 1:last + 1], axis=1)
    scales = target_span / np.maximum(prefix_mass, 1e-10)
    scaled = rates * scales[:, None]
    design = np.asarray([
        np.sum(scaled[:, 1:anchor + 1], axis=1) for anchor in anchors], float)
    target = np.asarray([float(y[anchor] - w0) for anchor in anchors], float)
    normalizer = max(float(np.median(np.abs(target))), 1e-8)
    design, target = design / normalizer, target / normalizer
    k = rates.shape[0]
    if prior is None:
        prior = np.full(k, 1.0 / k)
    prior = np.maximum(np.asarray(prior, float), 0.0)
    prior /= max(float(prior.sum()), 1e-12)

    def objective(weights):
        residual = design @ weights - target
        return (float(residual @ residual) + float(prior_weight) *
                float((weights - prior) @ (weights - prior)))

    fit = minimize(objective, prior.copy(), method="SLSQP",
                   bounds=[(0.0, 1.0)] * k,
                   constraints={"type": "eq", "fun": lambda value: value.sum() - 1.0},
                   options={"ftol": 1e-12, "maxiter": 1000})
    weights = fit.x if fit.success else prior
    weights = np.maximum(weights, 0.0)
    weights /= max(float(weights.sum()), 1e-12)
    rate = weights @ scaled
    rate[0] = 0.0
    return rate, {"weights": weights, "scales": scales,
                  "success": bool(fit.success), "message": str(fit.message),
                  "anchor_objective": objective(weights)}


def prequential_expert_rate(base_rates, y, anchors, w0, *, eta=1.0,
                            prior=None, recent_intervals=3):
    """Aggregate source and recent-rate experts by past-only anchor innovations.

    At anchor ``a_j``, source experts are scaled using anchors only through
    ``a_{j-1}``; the recent-rate expert uses only earlier interval slopes. Their
    one-step-ahead normalized squared losses determine exponential weights. Final
    source scales and recent suffix rates are then combined with those weights.
    """
    rates = np.maximum(np.asarray(base_rates, float), 0.0)
    if rates.ndim != 2:
        raise ValueError("base_rates must have shape (n_source_experts, n_steps)")
    y = np.asarray(y, float)
    known = np.asarray([0] + sorted(set(int(a) for a in anchors)), int)
    if len(known) < 3:
        raise ValueError("At least two anchors are required for prequential loss")
    n_base = rates.shape[0]
    k = n_base + 1
    prior = np.full(k, 1.0 / k) if prior is None else np.asarray(prior, float)
    prior = np.maximum(prior, 1e-12)
    prior /= prior.sum()
    losses = np.zeros(k, float)
    counts = np.zeros(k, int)
    interval_slopes = []
    innovations = []
    for j in range(1, len(known)):
        left, right = int(known[j - 1]), int(known[j])
        gap = max(0.0, float(y[right] - y[left]))
        if j >= 2:
            previous_span = max(0.0, float(y[left] - w0))
            previous_mass = np.sum(rates[:, 1:left + 1], axis=1)
            source_scales = previous_span / np.maximum(previous_mass, 1e-10)
            source_predictions = (source_scales *
                                  np.sum(rates[:, left + 1:right + 1], axis=1))
            recent_count = min(int(recent_intervals), len(interval_slopes))
            recent_prediction = (float(np.median(interval_slopes[-recent_count:])) *
                                 (right - left))
            predictions = np.r_[source_predictions, recent_prediction]
            past_gaps = np.diff(y[known[:j]])
            normalizer = max(float(np.median(np.abs(past_gaps))), abs(gap), 1e-8)
            step_loss = ((predictions - gap) / normalizer) ** 2
            step_loss = np.minimum(step_loss, 25.0)
            losses += step_loss
            counts += 1
            innovations.append(step_loss)
        interval_slopes.append(gap / max(1, right - left))
    average_loss = losses / np.maximum(counts, 1)
    logits = np.log(prior) - float(eta) * average_loss
    logits -= np.max(logits)
    weights = np.exp(logits)
    weights /= weights.sum()

    last = int(known[-1])
    target_span = max(0.0, float(y[last] - w0))
    final_mass = np.sum(rates[:, 1:last + 1], axis=1)
    scales = target_span / np.maximum(final_mass, 1e-10)
    scaled_sources = rates * scales[:, None]
    recent = recent_anchor_rate(y, anchors, rates.shape[1], recent_intervals)
    all_rates = np.vstack([scaled_sources, recent])
    combined = weights @ all_rates
    combined[0] = 0.0
    return combined, {"weights": weights, "scales": scales,
                      "average_loss": average_loss,
                      "innovations": np.asarray(innovations)}
