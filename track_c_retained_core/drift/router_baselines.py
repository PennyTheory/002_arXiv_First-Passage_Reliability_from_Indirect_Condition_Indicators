"""Baselines and decision metrics for POINT/SET/REFUSE routing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from drift.identification_router import OutputMode


DECISION_LOSS = {
    OutputMode.POINT: {
        OutputMode.POINT: 0.0, OutputMode.SET: 0.2, OutputMode.REFUSE: 0.5},
    OutputMode.SET: {
        OutputMode.POINT: 1.0, OutputMode.SET: 0.0, OutputMode.REFUSE: 0.3},
    OutputMode.REFUSE: {
        OutputMode.POINT: 2.0, OutputMode.SET: 1.0, OutputMode.REFUSE: 0.0},
}


@dataclass(frozen=True)
class RoutingCase:
    name: str
    oracle: OutputMode
    point_squared_error: float
    set_covered: bool
    set_width: float


def decision_loss(oracle: OutputMode, decision: OutputMode) -> float:
    return float(DECISION_LOSS[OutputMode(oracle)][OutputMode(decision)])


def mahalanobis_scores(
    source: np.ndarray, target: np.ndarray, *, ridge: float = 1e-6,
) -> tuple[np.ndarray, float]:
    """Return target scores and a source-only 95% leave-one-out threshold."""
    source = np.asarray(source, float)
    target = np.asarray(target, float)
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
        raise ValueError("source and target must be 2D arrays with equal columns")
    mean = source.mean(axis=0)
    covariance = np.cov(source, rowvar=False)
    covariance = np.atleast_2d(covariance)
    covariance += ridge * np.trace(covariance) / max(len(mean), 1) * np.eye(len(mean))
    precision = np.linalg.pinv(covariance)

    def score(values, center, inverse):
        delta = values - center
        return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", delta, inverse, delta), 0.0))

    target_scores = score(target, mean, precision)
    source_scores = []
    for index in range(len(source)):
        retained = np.delete(source, index, axis=0)
        center = retained.mean(axis=0)
        covariance_i = np.atleast_2d(np.cov(retained, rowvar=False))
        covariance_i += ridge * np.trace(covariance_i) / max(len(mean), 1) * np.eye(len(mean))
        source_scores.append(score(source[index:index + 1], center,
                                   np.linalg.pinv(covariance_i))[0])
    threshold = float(np.quantile(source_scores, 0.95, method="higher"))
    return target_scores, threshold


def baseline_decisions(
    *, ensemble_variance: Sequence[float], ensemble_threshold: float,
    ood_score: Sequence[float], ood_threshold: float,
    conformal_available: Sequence[bool], estimated_risk: Sequence[float],
    risk_threshold: float,
) -> dict[str, tuple[OutputMode, ...]]:
    variance = np.asarray(ensemble_variance, float)
    ood = np.asarray(ood_score, float)
    risk = np.asarray(estimated_risk, float)
    conformal = np.asarray(conformal_available, bool)
    lengths = {len(variance), len(ood), len(risk), len(conformal)}
    if len(lengths) != 1:
        raise ValueError("all routing diagnostics must have equal length")
    n = len(variance)
    return {
        "Always POINT": tuple([OutputMode.POINT] * n),
        "Ensemble variance": tuple(
            OutputMode.POINT if value <= ensemble_threshold else OutputMode.REFUSE
            for value in variance),
        "Mahalanobis OOD": tuple(
            OutputMode.POINT if value <= ood_threshold else OutputMode.REFUSE
            for value in ood),
        "Conformal only": tuple(
            OutputMode.SET if available else OutputMode.REFUSE
            for available in conformal),
        "Selective risk": tuple(
            OutputMode.POINT if value <= risk_threshold else OutputMode.REFUSE
            for value in risk),
    }


def summarize_routing_policy(
    policy: str, cases: Sequence[RoutingCase], decisions: Sequence[OutputMode],
) -> dict[str, float | str | int]:
    if len(cases) != len(decisions):
        raise ValueError("cases and decisions must have equal length")
    oracle = np.asarray([case.oracle.value for case in cases])
    selected = np.asarray([OutputMode(value).value for value in decisions])
    point_mask = selected == OutputMode.POINT.value
    accepted = selected != OutputMode.REFUSE.value
    set_mask = selected == OutputMode.SET.value
    oracle_refuse = oracle == OutputMode.REFUSE.value
    oracle_point = oracle == OutputMode.POINT.value
    invalid_points = point_mask & (oracle != OutputMode.POINT.value)
    losses = [decision_loss(case.oracle, OutputMode(decision))
              for case, decision in zip(cases, decisions)]
    point_errors = [case.point_squared_error for case, is_point
                    in zip(cases, point_mask) if is_point]
    set_coverage = [case.set_covered for case, is_set
                    in zip(cases, set_mask) if is_set]
    set_widths = [case.set_width for case, is_set
                  in zip(cases, set_mask) if is_set and np.isfinite(case.set_width)]
    return {
        "policy": policy,
        "n_requests": len(cases),
        "route_accuracy": float(np.mean(oracle == selected)),
        "invalid_point_rate": float(invalid_points.sum() / max(point_mask.sum(), 1)),
        "unsafe_acceptance_rate": float(
            np.sum(oracle_refuse & accepted) / max(oracle_refuse.sum(), 1)),
        "conservative_error_rate": float(
            np.sum(oracle_point & (selected != OutputMode.POINT.value))
            / max(oracle_point.sum(), 1)),
        "selection_rate": float(np.mean(accepted)),
        "selective_point_risk": float(np.mean(point_errors)) if point_errors else np.nan,
        "set_coverage": float(np.mean(set_coverage)) if set_coverage else np.nan,
        "mean_set_width": float(np.mean(set_widths)) if set_widths else np.nan,
        "decision_regret": float(np.mean(losses)),
    }
