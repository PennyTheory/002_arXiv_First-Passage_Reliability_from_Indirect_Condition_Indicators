"""Partial identification for anchor-conditioned positive rate measures.

The target increment is represented as a positive reweighting of a source-rate
measure. Prefix anchor gaps impose linear integral constraints on that
reweighting. Linear programs then return sharp suffix state bounds within the
declared transport class; infeasibility is reported rather than hidden.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class IdentifiedSet:
    """A compact polytope for positive transport coefficients."""

    measure: np.ndarray
    basis: np.ndarray
    anchor_design: np.ndarray
    anchor_gaps: np.ndarray
    tolerance: np.ndarray
    a_ub: np.ndarray
    b_ub: np.ndarray
    bounds: tuple
    n_coefficients: int
    feasible: bool
    witness: np.ndarray | None
    message: str


def hat_basis(coordinate, knots):
    """Non-negative piecewise-linear partition-of-unity basis."""
    coordinate = np.asarray(coordinate, dtype=float)
    knots = np.asarray(knots, dtype=float)
    if len(knots) == 1:
        return np.ones((len(coordinate), 1), dtype=float)
    clipped = np.clip(coordinate, knots[0], knots[-1])
    basis = np.zeros((len(coordinate), len(knots)), dtype=float)
    pos = np.searchsorted(knots, clipped, side="right") - 1
    pos = np.clip(pos, 0, len(knots) - 2)
    left, right = knots[pos], knots[pos + 1]
    weight = (clipped - left) / np.maximum(right - left, 1e-12)
    rows = np.arange(len(coordinate))
    basis[rows, pos] = 1.0 - weight
    basis[rows, pos + 1] = weight
    return basis


def rate_basis(rate, prefix_end, n_basis=4, floor_fraction=1e-4):
    """Construct a positive source measure and a prefix-fitted rate basis.

    A small source-rate-relative floor prevents a zero source measure from making
    a positive observed anchor gap impossible by construction. Knots use prefix
    values only; future coordinates are merely evaluated and clipped to that
    prefix support.
    """
    rate = np.maximum(np.asarray(rate, dtype=float), 0.0)
    prefix_end = int(np.clip(prefix_end, 1, len(rate) - 1))
    positive = rate[1:prefix_end + 1]
    reference = float(np.median(positive[positive > 0])) \
        if np.any(positive > 0) else 1.0
    measure = np.maximum(rate, reference * float(floor_fraction))
    measure[0] = 0.0
    coordinate = np.log1p(measure / max(reference, 1e-12))
    n_basis = int(np.clip(n_basis, 1, max(1, prefix_end)))
    knots = np.unique(np.quantile(
        coordinate[1:prefix_end + 1], np.linspace(0.0, 1.0, n_basis)))
    return measure, hat_basis(coordinate, knots), knots


def build_identified_set(rate, y, anchors, w0, *, n_basis=4,
                         min_scale=0.01, max_scale=30.0,
                         relative_tolerance=0.05, absolute_tolerance=0.0,
                         tv_budget=10.0, floor_fraction=1e-4):
    """Build the prefix-anchor feasible transport set.

    For coefficient vector ``c``, each anchor displacement from the initial
    state is ``A[j] @ c``. The set uses
    ``|A c - d| <= epsilon``, box constraints, and
    ``sum(abs(diff(c))) <= tv_budget``. Auxiliary variables linearize total
    variation, so all subsequent bounds are standard linear programs.
    """
    y = np.asarray(y, dtype=float)
    anchors = sorted(set(int(a) for a in anchors))
    if not anchors:
        raise ValueError("At least one prefix anchor is required")
    if anchors[0] < 1 or anchors[-1] >= len(y):
        raise ValueError("Anchor indices must lie in [1, len(y)-1]")
    measure, basis, _ = rate_basis(
        rate, anchors[-1], n_basis=n_basis, floor_fraction=floor_fraction)
    m = basis.shape[1]
    rows, gaps = [], []
    for anchor in anchors:
        segment = slice(1, anchor + 1)
        rows.append(np.sum(measure[segment, None] * basis[segment], axis=0))
        gaps.append(float(y[anchor] - w0))
    design = np.asarray(rows, dtype=float)
    gaps = np.asarray(gaps, dtype=float)
    gap_scale = max(float(np.median(np.abs(gaps))), 1e-10)
    tolerance = (float(absolute_tolerance) + float(relative_tolerance) *
                 np.maximum(np.abs(gaps), gap_scale))

    n_tv = max(0, m - 1)
    n_var = m + n_tv
    inequalities, limits = [], []

    anchor_pad = np.pad(design, ((0, 0), (0, n_tv)))
    inequalities.extend([anchor_pad, -anchor_pad])
    limits.extend([gaps + tolerance, -gaps + tolerance])

    if n_tv:
        difference = np.diff(np.eye(m), axis=0)
        inequalities.extend([
            np.hstack([difference, -np.eye(n_tv)]),
            np.hstack([-difference, -np.eye(n_tv)]),
            np.hstack([np.zeros((1, m)), np.ones((1, n_tv))]),
        ])
        limits.extend([np.zeros(n_tv), np.zeros(n_tv),
                       np.asarray([float(tv_budget)])])
    a_ub = np.vstack(inequalities)
    b_ub = np.concatenate(limits)
    bounds = tuple([(float(min_scale), float(max_scale))] * m +
                   [(0.0, None)] * n_tv)
    fit = linprog(np.zeros(n_var), A_ub=a_ub, b_ub=b_ub, bounds=bounds,
                  method="highs")
    witness = fit.x[:m].copy() if fit.success else None
    return IdentifiedSet(
        measure=measure, basis=basis, anchor_design=design, anchor_gaps=gaps,
        tolerance=tolerance, a_ub=a_ub, b_ub=b_ub, bounds=bounds,
        n_coefficients=m, feasible=bool(fit.success), witness=witness,
        message=str(fit.message))


def identified_envelope(rate, y, anchors, w0, **set_kwargs):
    """Return sharp suffix state bounds under the identified transport set."""
    rate = np.asarray(rate, dtype=float)
    y = np.asarray(y, dtype=float)
    anchors = sorted(set(int(a) for a in anchors))
    identified = build_identified_set(rate, y, anchors, w0, **set_kwargs)
    lower = np.full(len(rate), np.nan, dtype=float)
    upper = np.full(len(rate), np.nan, dtype=float)
    last = anchors[-1]
    known = np.asarray([0] + anchors, dtype=int)
    lower[known] = y[known]
    upper[known] = y[known]
    if not identified.feasible:
        return lower, upper, identified

    cumulative = np.cumsum(identified.measure[last + 1:, None] *
                           identified.basis[last + 1:], axis=0)
    n_var = len(identified.bounds)
    for offset, objective in enumerate(cumulative, start=last + 1):
        full_objective = np.pad(objective, (0, n_var - len(objective)))
        low_fit = linprog(full_objective, A_ub=identified.a_ub,
                          b_ub=identified.b_ub, bounds=identified.bounds,
                          method="highs")
        high_fit = linprog(-full_objective, A_ub=identified.a_ub,
                           b_ub=identified.b_ub, bounds=identified.bounds,
                           method="highs")
        if not (low_fit.success and high_fit.success):
            return (np.full(len(rate), np.nan), np.full(len(rate), np.nan),
                    IdentifiedSet(**{**identified.__dict__, "feasible": False,
                                    "message": "Suffix objective LP failed"}))
        lower[offset] = y[last] + low_fit.fun
        upper[offset] = y[last] - high_fit.fun
    return lower, upper, identified


def minimum_feasible_tolerance(rate, y, anchors, w0, *, upper_limit=10.0,
                               iterations=28, **set_kwargs):
    """Find the smallest relative anchor radius yielding a nonempty set.

    The search uses prefix anchors only. It is useful as a transport-compatibility
    diagnostic: exceeding a validation-selected radius signals that the declared
    source-to-target class has been falsified by the observed prefix.
    """
    parameters = dict(set_kwargs)
    parameters.pop("relative_tolerance", None)

    def feasible(tolerance):
        return build_identified_set(
            rate, y, anchors, w0, relative_tolerance=tolerance,
            **parameters).feasible

    if feasible(0.0):
        return 0.0
    low, high = 0.0, 0.01
    while high < upper_limit and not feasible(high):
        low, high = high, min(float(upper_limit), 2.0 * high)
    if not feasible(high):
        return np.inf
    for _ in range(int(iterations)):
        middle = 0.5 * (low + high)
        if feasible(middle):
            high = middle
        else:
            low = middle
    return float(high)


def interval_metrics(y, lower, upper, mask):
    """Coverage and scale-free width diagnostics on a held-out suffix."""
    y, lower, upper = map(lambda value: np.asarray(value, dtype=float),
                          (y, lower, upper))
    valid = np.asarray(mask, dtype=bool) & np.isfinite(y + lower + upper)
    if not np.any(valid):
        return {"coverage": np.nan, "mean_width": np.nan,
                "normalized_width": np.nan, "n_eval": 0}
    suffix_span = max(float(np.ptp(y[valid])), 1e-10)
    width = upper[valid] - lower[valid]
    return {
        "coverage": float(np.mean((y[valid] >= lower[valid]) &
                                  (y[valid] <= upper[valid]))),
        "mean_width": float(np.mean(width)),
        "normalized_width": float(np.mean(width) / suffix_span),
        "n_eval": int(np.sum(valid)),
    }


def minimax_interval_action(lower, upper, rejection_cost):
    """Return the squared-loss minimax point action or an explicit rejection.

    For an identified interval [lower, upper], its midpoint minimizes the
    maximum squared error and has worst-case risk ((upper-lower)/2)^2. A fixed
    rejection action is therefore preferable exactly when that risk exceeds
    the declared rejection cost. Non-finite or reversed intervals reject.
    """
    lower, upper = np.broadcast_arrays(
        np.asarray(lower, dtype=float), np.asarray(upper, dtype=float))
    rejection_cost = float(rejection_cost)
    if rejection_cost < 0 or not np.isfinite(rejection_cost):
        raise ValueError("rejection_cost must be finite and non-negative")
    valid = np.isfinite(lower + upper) & (upper >= lower)
    midpoint = 0.5 * (lower + upper)
    radius = 0.5 * (upper - lower)
    worst_case_risk = radius ** 2
    accept = valid & (worst_case_risk <= rejection_cost)
    action = np.where(accept, midpoint, np.nan)
    return action, accept, worst_case_risk
