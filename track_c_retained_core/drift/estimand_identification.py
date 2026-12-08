"""Estimand-specific quotient identification and output routing.

The API deliberately has no target-outcome or latent-truth argument.  It audits a
request using the legally available observation map, a requested functional, a
declared compatible class, and existing support/calibration/provenance evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import ceil
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import linprog

from drift.identification_router import OutputMode, RouteDecision, SetKind


class Estimand(str, Enum):
    OBSERVED_Y_KNOWN_PROTOCOL = "OBSERVED_Y_KNOWN_PROTOCOL"
    REFERENCE_PROTOCOL_Y = "REFERENCE_PROTOCOL_Y"
    LATENT_STATE = "LATENT_STATE"
    DEGRADATION_INCREMENT = "DEGRADATION_INCREMENT"
    KNEE_HAZARD = "KNEE_HAZARD"
    KNEE_TIME = "KNEE_TIME"
    OBSERVED_Y_UNKNOWN_CONTROL = "OBSERVED_Y_UNKNOWN_CONTROL"


@dataclass(frozen=True)
class EstimandRequest:
    name: str
    estimand: Estimand
    horizon: int
    future_controls_known: bool
    bounded_scenario_declared: bool = False
    reference_protocol_requested: bool = False
    reference_protocol_connected: bool = True
    transition_supported: bool = True
    calibration_units: int = 0
    alpha: float = 0.10
    calibration_assumptions_hold: bool = True
    provenance_valid: bool = True
    target_suffix_used_for_routing: bool = False
    state_origin_fixed: bool = True
    state_scale_fixed: bool = True
    knee_precursor_observed: bool = False
    knee_hazard_family_identified: bool = False
    require_finite_sample_calibration: bool = True
    refusal_cost: float | None = None
    maximum_action_width: float | None = None
    route_stability_threshold: float = 0.90


@dataclass(frozen=True)
class LocalInvarianceCertificate:
    observation_rows: int
    parameter_dimension: int
    observation_rank: int
    nullity: int
    singular_values: tuple[float, ...]
    tolerance: float
    nullspace_sensitivity: float
    normalized_sensitivity: float
    locally_invariant: bool
    bootstrap_invariance_probability: float


@dataclass(frozen=True)
class ProjectedSetCertificate:
    nonempty: bool
    bounded: bool
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    diameter: float
    maximum_coordinate_width: float
    exact: bool
    method: str
    solver_status: str
    naive_outer_diameter: float | None = None


@dataclass(frozen=True)
class EstimandIdentificationCertificate:
    request: EstimandRequest
    local: LocalInvarianceCertificate | None
    projection: ProjectedSetCertificate
    projection_singleton: bool
    finite_sample_calibrated: bool
    route_stability: float
    route: RouteDecision


def _as_vector(value) -> np.ndarray:
    array = np.asarray(value, float)
    return array.reshape(-1)


def finite_difference_jacobian(
    function: Callable[[np.ndarray], np.ndarray],
    theta: Sequence[float],
    *,
    relative_step: float = 1e-5,
) -> np.ndarray:
    theta = np.asarray(theta, float).reshape(-1)
    baseline = _as_vector(function(theta))
    jacobian = np.empty((len(baseline), len(theta)), float)
    for index in range(len(theta)):
        step = relative_step * max(abs(theta[index]), 1.0)
        plus, minus = theta.copy(), theta.copy()
        plus[index] += step
        minus[index] -= step
        jacobian[:, index] = (
            _as_vector(function(plus)) - _as_vector(function(minus))) / (2.0 * step)
    if not np.isfinite(jacobian).all():
        raise ValueError("finite-difference Jacobian contains non-finite values")
    return jacobian


def _nullspace(jacobian: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray, int]:
    jacobian = np.asarray(jacobian, float)
    if jacobian.ndim != 2:
        raise ValueError("jacobian must be two-dimensional")
    _, singular, vh = np.linalg.svd(jacobian, full_matrices=True)
    threshold = tolerance * max(jacobian.shape) * (singular[0] if singular.size else 1.0)
    rank = int(np.sum(singular > threshold))
    return vh[rank:].T.copy(), singular, rank


def certify_local_invariance(
    observation_map: Callable[[np.ndarray], np.ndarray],
    estimand_map: Callable[[np.ndarray], np.ndarray],
    theta: Sequence[float],
    *,
    tolerance: float = 1e-8,
    invariance_tolerance: float = 1e-6,
    bootstrap_samples: int = 100,
    seed: int = 20260724,
) -> LocalInvarianceCertificate:
    observation_jacobian = finite_difference_jacobian(observation_map, theta)
    estimand_jacobian = finite_difference_jacobian(estimand_map, theta)
    nullspace, singular, rank = _nullspace(observation_jacobian, tolerance)
    silent_effect = estimand_jacobian @ nullspace
    sensitivity = float(np.linalg.norm(silent_effect, ord="fro"))
    denominator = max(float(np.linalg.norm(estimand_jacobian, ord="fro")), 1e-12)
    normalized = sensitivity / denominator
    invariant = normalized <= invariance_tolerance

    rng = np.random.default_rng(seed)
    outcomes = []
    for _ in range(int(bootstrap_samples)):
        indices = rng.integers(0, observation_jacobian.shape[0],
                               observation_jacobian.shape[0])
        sampled = observation_jacobian[indices]
        sampled_nullspace, _, _ = _nullspace(sampled, tolerance)
        effect = estimand_jacobian @ sampled_nullspace
        ratio = float(np.linalg.norm(effect, ord="fro")) / denominator
        outcomes.append(ratio <= invariance_tolerance)
    probability = float(np.mean(outcomes)) if outcomes else float(invariant)
    return LocalInvarianceCertificate(
        observation_rows=observation_jacobian.shape[0],
        parameter_dimension=observation_jacobian.shape[1],
        observation_rank=rank,
        nullity=observation_jacobian.shape[1] - rank,
        singular_values=tuple(float(value) for value in singular),
        tolerance=float(tolerance),
        nullspace_sensitivity=sensitivity,
        normalized_sensitivity=normalized,
        locally_invariant=invariant,
        bootstrap_invariance_probability=probability,
    )


def certify_candidate_projection(
    estimand_values: Sequence[Sequence[float] | np.ndarray | float],
    *,
    exact: bool,
    method: str,
    naive_outer_values: Sequence[Sequence[float] | np.ndarray | float] | None = None,
) -> ProjectedSetCertificate:
    values = np.asarray([_as_vector(value) for value in estimand_values], float)
    if values.ndim != 2 or len(values) == 0 or not np.isfinite(values).all():
        return ProjectedSetCertificate(
            False, False, (), (), float("nan"), float("nan"), exact,
            method, "empty or non-finite candidate class", None)
    lower, upper = values.min(axis=0), values.max(axis=0)
    widths = upper - lower
    naive_diameter = None
    if naive_outer_values is not None:
        naive = np.asarray([_as_vector(value) for value in naive_outer_values], float)
        if naive.ndim != 2 or naive.shape[1] != values.shape[1]:
            raise ValueError("naive outer values must match estimand dimension")
        naive_diameter = float(np.linalg.norm(naive.max(0) - naive.min(0)))
    return ProjectedSetCertificate(
        nonempty=True, bounded=True,
        lower=tuple(float(value) for value in lower),
        upper=tuple(float(value) for value in upper),
        diameter=float(np.linalg.norm(widths)),
        maximum_coordinate_width=float(np.max(widths)),
        exact=bool(exact), method=method, solver_status="success",
        naive_outer_diameter=naive_diameter,
    )


def certify_linear_projection(
    estimand_matrix: np.ndarray,
    estimand_offset: Sequence[float] | float,
    *,
    a_ub: np.ndarray | None = None,
    b_ub: np.ndarray | None = None,
    a_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    naive_bounds: Sequence[tuple[float | None, float | None]] | None = None,
) -> ProjectedSetCertificate:
    matrix = np.atleast_2d(np.asarray(estimand_matrix, float))
    offset = np.broadcast_to(np.asarray(estimand_offset, float), (matrix.shape[0],))
    n_parameters = matrix.shape[1]
    if bounds is None:
        bounds = [(None, None)] * n_parameters
    feasibility = linprog(
        np.zeros(n_parameters), A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
        bounds=bounds, method="highs")
    if not feasibility.success:
        return ProjectedSetCertificate(
            False, False, (), (), float("nan"), float("nan"), True,
            "linear-program projection", feasibility.message, None)
    lower, upper = [], []
    for row, intercept in zip(matrix, offset):
        low = linprog(row, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                      bounds=bounds, method="highs")
        high = linprog(-row, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                       bounds=bounds, method="highs")
        if low.status == 3 or high.status == 3:
            return ProjectedSetCertificate(
                True, False, (), (), float("inf"), float("inf"), True,
                "linear-program projection", "unbounded", None)
        if not low.success or not high.success:
            return ProjectedSetCertificate(
                False, False, (), (), float("nan"), float("nan"), True,
                "linear-program projection", low.message or high.message, None)
        lower.append(float(low.fun + intercept))
        upper.append(float(-high.fun + intercept))
    widths = np.asarray(upper) - np.asarray(lower)

    naive_diameter = None
    if naive_bounds is not None:
        naive = certify_linear_projection(
            matrix, offset, bounds=naive_bounds, naive_bounds=None)
        naive_diameter = naive.diameter
    return ProjectedSetCertificate(
        True, True, tuple(lower), tuple(upper),
        float(np.linalg.norm(widths)), float(np.max(widths)), True,
        "linear-program projection", "success", naive_diameter)


def _minimum_calibration_units(alpha: float) -> int:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    return max(1, ceil(1.0 / alpha) - 1)


def _singleton(projection: ProjectedSetCertificate, tolerance: float) -> bool:
    if not projection.nonempty or not projection.bounded:
        return False
    scale = max(
        max((abs(value) for value in projection.lower + projection.upper), default=1.0),
        1.0)
    return projection.maximum_coordinate_width <= tolerance * scale


def build_estimand_certificate(
    request: EstimandRequest,
    projection: ProjectedSetCertificate,
    *,
    local: LocalInvarianceCertificate | None = None,
    projection_tolerance: float = 1e-6,
    route_stability: float | None = None,
) -> EstimandIdentificationCertificate:
    estimand = Estimand(request.estimand)
    calibrated = (
        not request.require_finite_sample_calibration
        or (
            request.calibration_assumptions_hold
            and request.calibration_units >= _minimum_calibration_units(request.alpha)
            and not request.target_suffix_used_for_routing
        )
    )
    singleton = _singleton(projection, projection_tolerance)
    local_ok = local is None or local.locally_invariant
    stability = (
        local.bootstrap_invariance_probability if route_stability is None and local
        else (1.0 if route_stability is None else float(route_stability)))

    reasons = []
    if not request.provenance_valid or request.target_suffix_used_for_routing:
        reasons.append("provenance is invalid or a target suffix entered routing")
    if not request.transition_supported:
        reasons.append("target transition is outside declared support")
    if estimand is Estimand.REFERENCE_PROTOCOL_Y and (
            not request.reference_protocol_connected):
        reasons.append("requested reference protocol is disconnected")
    if estimand in (Estimand.LATENT_STATE, Estimand.DEGRADATION_INCREMENT):
        if not request.state_origin_fixed:
            reasons.append("latent origin changes the requested estimand")
        if not request.state_scale_fixed:
            reasons.append("latent scale changes the requested estimand")
    if estimand is Estimand.KNEE_TIME and not request.knee_precursor_observed:
        reasons.append("exact future knee time has no observed precursor")
    if estimand is Estimand.KNEE_HAZARD and not request.knee_hazard_family_identified:
        reasons.append("knee hazard family is not identified")

    unknown_controls = estimand is Estimand.OBSERVED_Y_UNKNOWN_CONTROL
    controls_bounded = request.future_controls_known or request.bounded_scenario_declared
    if unknown_controls and not controls_bounded:
        reasons.append("future controls are unknown and no bounded scenario is declared")
    if not projection.nonempty:
        reasons.append("estimand projection is empty")
    elif not projection.bounded:
        reasons.append("estimand projection is unbounded")
    elif not singleton:
        reasons.append("estimand projection is not a singleton")
    if not local_ok:
        reasons.append("estimand changes along a local observational null direction")
    if not calibrated:
        reasons.append("finite-sample calibration is unavailable")
    if stability < request.route_stability_threshold:
        reasons.append("route stability is below the declared threshold")

    action_limit = request.maximum_action_width
    if action_limit is None and request.refusal_cost is not None:
        action_limit = 2.0 * np.sqrt(max(request.refusal_cost, 0.0))
    too_wide = (
        projection.nonempty and projection.bounded and action_limit is not None
        and projection.maximum_coordinate_width > action_limit)
    if too_wide:
        reasons.append("estimand projection exceeds the actionable width")

    point_conditions = (
        singleton and local_ok and calibrated and request.transition_supported
        and request.provenance_valid and not request.target_suffix_used_for_routing
        and not (estimand is Estimand.REFERENCE_PROTOCOL_Y
                 and not request.reference_protocol_connected)
        and not (estimand in (Estimand.LATENT_STATE, Estimand.DEGRADATION_INCREMENT)
                 and (not request.state_origin_fixed or not request.state_scale_fixed))
        and not (estimand is Estimand.KNEE_TIME
                 and not request.knee_precursor_observed)
        and not (estimand is Estimand.KNEE_HAZARD
                 and not request.knee_hazard_family_identified)
        and not (unknown_controls and not controls_bounded)
        and stability >= request.route_stability_threshold
    )
    if point_conditions:
        route = RouteDecision(
            OutputMode.POINT, True, calibrated, True,
            ("requested estimand is invariant on the compatible observational class",),
            ())
        return EstimandIdentificationCertificate(
            request, local, projection, True, calibrated, stability, route)

    finite_set = projection.nonempty and projection.bounded and controls_bounded
    if finite_set and not too_wide:
        kinds = []
        if not singleton or not local_ok or estimand in (
                Estimand.LATENT_STATE, Estimand.DEGRADATION_INCREMENT,
                Estimand.REFERENCE_PROTOCOL_Y, Estimand.KNEE_HAZARD,
                Estimand.KNEE_TIME):
            kinds.append(SetKind.IDENTIFICATION)
        if unknown_controls and request.bounded_scenario_declared:
            kinds.append(SetKind.SCENARIO)
        if request.require_finite_sample_calibration:
            kinds.append(SetKind.PREDICTION)
        route = RouteDecision(
            OutputMode.SET, singleton and local_ok, calibrated, True,
            tuple(dict.fromkeys(reasons + ["a bounded estimand projection remains"])),
            tuple(dict.fromkeys(kinds)))
    else:
        route = RouteDecision(
            OutputMode.REFUSE, False, calibrated, finite_set,
            tuple(dict.fromkeys(reasons)), ())
    return EstimandIdentificationCertificate(
        request, local, projection, singleton, calibrated, stability, route)


def quadratic_gauge_candidates(
    latent: Sequence[float],
    *,
    original_quadratic: float,
    candidate_quadratics: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return equivalent latent paths and exactly invariant bridge states."""
    latent = np.asarray(latent, float)
    bridge_state = latent + original_quadratic * np.square(latent)
    paths = []
    for quadratic in candidate_quadratics:
        quadratic = float(quadratic)
        if quadratic < 0:
            raise ValueError("quadratic candidates must be non-negative")
        if quadratic == 0.0:
            transformed = bridge_state.copy()
        else:
            if np.any(1.0 + 4.0 * quadratic * bridge_state < 0.0):
                raise ValueError("quadratic inverse is outside its real-valued domain")
            transformed = (
                np.sqrt(1.0 + 4.0 * quadratic * bridge_state) - 1.0
            ) / (2.0 * quadratic)
        paths.append(transformed)
    paths = np.asarray(paths)
    invariant = paths + np.asarray(candidate_quadratics)[:, None] * np.square(paths)
    return paths, invariant
