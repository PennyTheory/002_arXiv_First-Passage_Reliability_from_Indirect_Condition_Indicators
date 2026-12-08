"""Post-selection coverage tools with physical-unit role separation.

All selectors in this module consume only gate-pool summaries.  A held physical
unit's outcome is reserved for evaluation after its set and route are frozen.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log, sqrt
from typing import Sequence

import numpy as np
from scipy.stats import beta


@dataclass(frozen=True)
class RoleRotation:
    held_fold: int
    evaluation_folds: tuple[int, ...]
    set_calibration_folds: tuple[int, ...]
    gate_selection_folds: tuple[int, ...]


@dataclass(frozen=True)
class GateCertificate:
    mode: str
    threshold: float | None
    candidate_count: int
    gate_units: int
    accepted_units: int
    failures: int
    empirical_failure: float
    exact_failure_upper: float
    epsilon: float
    certified_coverage_lower: float
    alpha: float
    delta: float
    strict_valid: bool


@dataclass(frozen=True)
class SplitTrajectoryBand:
    lower: np.ndarray
    upper: np.ndarray
    radius: float
    calibration_units: int
    order_rank: int


def five_fold_role_rotations(n_folds: int = 5) -> tuple[RoleRotation, ...]:
    """Rotate disjoint evaluation, set-calibration, and gate-selection folds."""
    if n_folds != 5:
        raise ValueError("the frozen protocol requires exactly five folds")
    rows = []
    for held in range(n_folds):
        rows.append(RoleRotation(
            held_fold=held,
            evaluation_folds=(held,),
            set_calibration_folds=((held + 1) % n_folds, (held + 2) % n_folds),
            gate_selection_folds=((held + 3) % n_folds, (held + 4) % n_folds),
        ))
    return tuple(rows)


def fixed_width_candidates() -> np.ndarray:
    """The preregistered finite gate class: 0, .05, ..., 1, and infinity."""
    return np.r_[np.linspace(0.0, 1.0, 21), np.inf]


def exact_binomial_interval(successes: int, total: int, alpha: float = 0.05):
    if total <= 0 or successes < 0 or successes > total:
        return np.nan, np.nan
    lower = 0.0 if successes == 0 else float(
        beta.ppf(alpha / 2, successes, total - successes + 1))
    upper = 1.0 if successes == total else float(
        beta.ppf(1 - alpha / 2, successes + 1, total - successes))
    return lower, upper


def one_sided_failure_upper(failures: int, total: int, delta: float = 0.10) -> float:
    """One-sided Clopper--Pearson upper confidence bound for failure risk."""
    if total <= 0:
        return 1.0
    if failures >= total:
        return 1.0
    return float(beta.ppf(1.0 - delta, failures + 1, total - failures))


def finite_class_epsilon(
    accepted_units: int, candidate_count: int, delta: float = 0.10,
) -> float:
    """Hoeffding/union-bound slack for a fixed finite gate class."""
    if accepted_units <= 0:
        return 1.0
    return float(min(1.0, sqrt(log(candidate_count / delta)
                               / (2.0 * accepted_units))))


def _gate_rows(widths, covered, candidates, delta):
    widths = np.asarray(widths, float)
    covered = np.asarray(covered, bool)
    candidates = np.asarray(candidates, float)
    if widths.ndim != 1 or covered.shape != widths.shape or not len(widths):
        raise ValueError("widths and covered must be nonempty equal vectors")
    rows = []
    for threshold in candidates:
        accepted = widths <= threshold
        n = int(accepted.sum())
        failures = int((~covered[accepted]).sum()) if n else 0
        empirical = failures / n if n else np.nan
        rows.append({
            "threshold": float(threshold),
            "gate_units": len(widths),
            "accepted_units": n,
            "acceptance": n / len(widths),
            "failures": failures,
            "empirical_failure": empirical,
            # Simultaneous family-wise control for selecting among fixed gates.
            "exact_failure_upper": one_sided_failure_upper(
                failures, n, delta / len(candidates)),
        })
    return rows


def select_risk_controlled_gate(
    widths: Sequence[float], covered: Sequence[bool], *,
    mode: str,
    alpha: float = 0.10,
    delta: float = 0.10,
    minimum_acceptance: float = 0.50,
    candidates: Sequence[float] | None = None,
) -> tuple[GateCertificate, list[dict]]:
    """Select strict-RCPS or alpha-plus-epsilon width gates on a separate pool."""
    if mode not in {"strict", "slack"}:
        raise ValueError("mode must be strict or slack")
    candidates = fixed_width_candidates() if candidates is None else np.asarray(candidates)
    rows = _gate_rows(widths, covered, candidates, delta)
    eligible = []
    for row in rows:
        if row["acceptance"] < minimum_acceptance or not np.isfinite(
                row["empirical_failure"]):
            continue
        if mode == "strict" and row["exact_failure_upper"] <= alpha:
            eligible.append(row)
        if mode == "slack" and row["empirical_failure"] <= alpha:
            eligible.append(row)
    chosen = eligible[0] if eligible else None
    if chosen is None:
        certificate = GateCertificate(
            mode=mode, threshold=None, candidate_count=len(candidates),
            gate_units=len(widths), accepted_units=0, failures=0,
            empirical_failure=np.nan, exact_failure_upper=1.0, epsilon=1.0,
            certified_coverage_lower=0.0, alpha=alpha, delta=delta,
            strict_valid=False)
    else:
        epsilon = finite_class_epsilon(
            chosen["accepted_units"], len(candidates), delta)
        lower = (1.0 - alpha if mode == "strict"
                 else max(0.0, 1.0 - alpha - epsilon))
        certificate = GateCertificate(
            mode=mode, threshold=chosen["threshold"],
            candidate_count=len(candidates), gate_units=len(widths),
            accepted_units=chosen["accepted_units"], failures=chosen["failures"],
            empirical_failure=chosen["empirical_failure"],
            exact_failure_upper=chosen["exact_failure_upper"], epsilon=epsilon,
            certified_coverage_lower=lower, alpha=alpha, delta=delta,
            strict_valid=(mode == "strict"))
    return certificate, rows


def split_trajectory_band(
    lower: Sequence[float], upper: Sequence[float], scale: Sequence[float],
    calibration_scores: Sequence[float], *, alpha: float = 0.10,
) -> SplitTrajectoryBand:
    """Expand one held structural/scenario path with disjoint trajectory scores."""
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    scale = np.maximum(np.asarray(scale, float), 1e-8)
    scores = np.sort(np.asarray(calibration_scores, float))
    if not (lower.shape == upper.shape == scale.shape) or not len(scores):
        raise ValueError("paths must align and calibration scores must be nonempty")
    rank = min(ceil((len(scores) + 1) * (1.0 - alpha)), len(scores))
    radius = float(scores[rank - 1])
    return SplitTrajectoryBand(
        lower=lower - radius * scale,
        upper=upper + radius * scale,
        radius=radius, calibration_units=len(scores), order_rank=rank)


def band_metrics(
    truth: Sequence[float], lower: Sequence[float], upper: Sequence[float],
    *, prefix_scale: float, suffix_normalizer: float | None = None,
) -> dict:
    truth = np.asarray(truth, float)
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    if not (truth.shape == lower.shape == upper.shape):
        raise ValueError("truth and band must align")
    covered = (truth >= lower) & (truth <= upper)
    mean_width = float(np.mean(upper - lower))
    result = {
        "complete_coverage": bool(np.all(covered)),
        "point_coverage": float(np.mean(covered)),
        "mean_width": mean_width,
        "prefix_normalized_width": mean_width / max(float(prefix_scale), 1e-8),
    }
    if suffix_normalizer is not None:
        result["suffix_normalized_width"] = mean_width / max(
            float(suffix_normalizer), 1e-8)
    return result


def typed_radius_bound(
    structural_radius: float, scenario_radius: float,
    dynamics_bias_radius: float, calibration_radius: float,
) -> float:
    """Computational counterpart of the typed triangle-inequality bound."""
    values = np.asarray([
        structural_radius, scenario_radius, dynamics_bias_radius,
        calibration_radius], float)
    if np.any(values < 0) or not np.isfinite(values).all():
        raise ValueError("typed radii must be finite and nonnegative")
    return float(values.sum())


def paired_unit_bootstrap(
    full_values: Sequence[float], comparator_values: Sequence[float], *,
    replicates: int = 2000, seed: int = 20260730,
) -> dict:
    """Bootstrap a paired physical-unit mean difference; no pseudo-replication."""
    full = np.asarray(full_values, float)
    comparator = np.asarray(comparator_values, float)
    if full.shape != comparator.shape or full.ndim != 1 or not len(full):
        raise ValueError("paired vectors must be nonempty and have equal shape")
    difference = full - comparator
    rng = np.random.default_rng(seed)
    samples = np.empty(replicates)
    for index in range(replicates):
        draw = rng.integers(0, len(difference), len(difference))
        samples[index] = np.mean(difference[draw])
    return {
        "n_physical_units": len(difference),
        "mean_difference_full_minus_comparator": float(np.mean(difference)),
        "lower_95": float(np.quantile(samples, 0.025)),
        "upper_95": float(np.quantile(samples, 0.975)),
        "bootstrap_replicates": int(replicates),
    }
