"""Causal mechanism-library selection with an explicit fallback option."""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from drift.expert_transport import recent_anchor_rate


def absolute_time_rate(source, n):
    """Transfer a source rate on the absolute acquisition-step coordinate.

    No target endpoint normalization is used.  If the requested sequence is
    longer than the source record, the final source rate is held constant.
    """
    source_rate = np.maximum(np.asarray(source["delta"], float), 0.0)
    rate = np.empty(int(n), float)
    copied = min(len(source_rate), len(rate))
    rate[:copied] = source_rate[:copied]
    if copied < len(rate):
        rate[copied:] = source_rate[-1]
    rate[0] = 0.0
    return rate


def rolling_origin_loss(rate, y, anchors, *, clip=5.0):
    """Score one-step-ahead anchor gaps using only earlier anchors."""
    rate = np.maximum(np.asarray(rate, float), 0.0)
    y = np.asarray(y, float)
    known = np.asarray([0] + sorted(set(int(a) for a in anchors)), int)
    losses = []
    for j in range(2, len(known)):
        left, right = int(known[j - 1]), int(known[j])
        past_span = max(0.0, float(y[left] - y[0]))
        past_mass = float(np.sum(rate[1:left + 1]))
        scale = past_span / max(past_mass, 1e-12)
        estimate = scale * float(np.sum(rate[left + 1:right + 1]))
        observed = max(0.0, float(y[right] - y[left]))
        past_gaps = np.diff(y[known[:j]])
        normalizer = max(float(np.median(np.abs(past_gaps))), 1e-8)
        losses.append(min(abs(estimate - observed) / normalizer, float(clip)))
    if not losses:
        return np.inf
    return float(np.mean(losses))


def recent_rolling_loss(y, anchors, *, recent_intervals=3, clip=5.0):
    """Strict rolling-origin loss for the recent positive-rate fallback."""
    y = np.asarray(y, float)
    known = np.asarray([0] + sorted(set(int(a) for a in anchors)), int)
    losses = []
    for j in range(2, len(known)):
        past_known = known[:j]
        slopes = np.diff(y[past_known]) / np.diff(past_known)
        count = min(int(recent_intervals), len(slopes))
        slope = max(0.0, float(np.median(slopes[-count:])))
        left, right = int(known[j - 1]), int(known[j])
        estimate = slope * (right - left)
        observed = max(0.0, float(y[right] - y[left]))
        normalizer = max(float(np.median(np.abs(np.diff(y[past_known])))), 1e-8)
        losses.append(min(abs(estimate - observed) / normalizer, float(clip)))
    if not losses:
        return np.inf
    return float(np.mean(losses))


def prefix_mean_distances(sources, target_x, last_anchor):
    """Standardized first-moment distance using target prefix covariates only."""
    pooled = np.concatenate([np.asarray(source["X"], float)
                             for source in sources])
    scaler = StandardScaler().fit(pooled)
    target_mean = scaler.transform(
        np.asarray(target_x[:int(last_anchor) + 1], float)).mean(axis=0)
    distances = {}
    for source in sources:
        source_mean = scaler.transform(np.asarray(source["X"], float)).mean(axis=0)
        distances[source["cond"]] = float(np.mean((target_mean - source_mean)**2))
    return distances


def source_distance_margin(sources):
    """Robust source-only threshold for a clearly separated nearest mechanism."""
    pooled = np.concatenate([np.asarray(source["X"], float)
                             for source in sources])
    scaler = StandardScaler().fit(pooled)
    means = [scaler.transform(np.asarray(source["X"], float)).mean(axis=0)
             for source in sources]
    gaps = []
    for i, mean in enumerate(means):
        distances = sorted(float(np.mean((mean - other)**2))
                           for j, other in enumerate(means) if i != j)
        if len(distances) >= 2:
            gaps.append(distances[1] - distances[0])
    return float(np.median(gaps)) if gaps else 0.0


def select_rate(candidates, sources, target, anchors, *, near_optimal=0.10):
    """Select a causally supported mechanism, otherwise use recent-rate.

    Candidates within ``near_optimal`` of the best rolling loss form an
    ambiguity set.  Prefix-only covariate distance breaks ties in that set.
    A learned mechanism is accepted only when its rolling loss is no larger
    than the fallback's loss; otherwise the method explicitly falls back.
    """
    if not anchors:
        raise ValueError("At least one prefix anchor is required")
    distances = prefix_mean_distances(sources, target["X"], max(anchors))
    rows = []
    for name, source_name, kind, rate in candidates:
        rows.append({
            "name": name, "source": source_name, "kind": kind,
            "rate": np.asarray(rate, float),
            "rolling_loss": rolling_origin_loss(rate, target["W"], anchors),
            "distance": distances[source_name],
        })
    best_loss = min(row["rolling_loss"] for row in rows)
    cutoff = best_loss * (1.0 + float(near_optimal)) + 1e-12
    ambiguity = [row for row in rows if row["rolling_loss"] <= cutoff]
    chosen = min(ambiguity, key=lambda row: (row["distance"],
                                             row["rolling_loss"], row["name"]))
    fallback_loss = recent_rolling_loss(target["W"], anchors)
    accepted = chosen["rolling_loss"] <= fallback_loss
    # A tiny rolling-loss advantage can be unstable when two source mechanisms
    # have different covariate support.  If one source is clearly isolated in
    # source-only feature space, prefer its tree expert provided its prefix loss
    # remains within a 10% tolerance of the simple fallback.
    ordered_sources = sorted(distances.items(), key=lambda item: item[1])
    nearest_source, nearest_distance = ordered_sources[0]
    nearest_margin = ((ordered_sources[1][1] - nearest_distance)
                      if len(ordered_sources) > 1 else 0.0)
    # Express target isolation relative to the typical source-only separation.
    # A ratio of 0.5 is fixed across families and avoids unit-dependent margins.
    margin_threshold = 0.5 * source_distance_margin(sources)
    nearest_rows = [row for row in rows
                    if row["source"] == nearest_source and row["kind"] == "covariate tree"]
    covariate_override = bool(
        nearest_rows and nearest_margin >= margin_threshold > 0.0 and
        nearest_rows[0]["rolling_loss"] <= 1.10 * fallback_loss)
    if covariate_override:
        chosen = nearest_rows[0]
        accepted = True
    if accepted:
        rate = chosen["rate"].copy()
        selected_name = chosen["name"]
    else:
        rate = recent_anchor_rate(target["W"], anchors, len(target["W"]))
        selected_name = "Recent positive-rate fallback"
    return rate, {
        "accepted": bool(accepted), "selected": selected_name,
        "selected_source": chosen["source"], "selected_kind": chosen["kind"],
        "selected_loss": chosen["rolling_loss"],
        "fallback_loss": fallback_loss, "best_loss": best_loss,
        "ambiguity_size": len(ambiguity), "distance": chosen["distance"],
        "nearest_margin": nearest_margin,
        "margin_threshold": margin_threshold,
        "covariate_override": covariate_override,
        "candidate_audit": rows,
    }
