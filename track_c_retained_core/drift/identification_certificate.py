"""Computable identification certificates for output routing.

The certificate separates design identification, support, structural-set geometry,
calibration, and provenance.  It deliberately reports diagnostics and thresholds;
none of the empirical checks proves an untestable invariance assumption.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import linprog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from drift.identification_router import (
    IdentificationRequest,
    IdentificationRouter,
    OutputMode,
    ProtocolGraphAudit,
    RouteDecision,
    audit_protocol_graph,
    minimum_calibration_units,
)


@dataclass(frozen=True)
class RankCertificate:
    n_rows: int
    n_columns: int
    rank: int
    smallest_singular_value: float
    condition_number: float
    bootstrap_full_rank_probability: float
    stable_full_rank: bool


@dataclass(frozen=True)
class SupportCertificate:
    n_source: int
    n_target: int
    classifier_auc: float
    target_to_source_distance_ratio: float
    supported: bool


@dataclass(frozen=True)
class SetGeometryCertificate:
    nonempty: bool
    bounded: bool
    diameter: float
    lower: tuple[float, ...]
    upper: tuple[float, ...]


@dataclass(frozen=True)
class CalibrationCertificate:
    units: int
    alpha: float
    required_units: int
    exchangeability_declared: bool
    finite_sample_available: bool


@dataclass(frozen=True)
class ProvenanceCertificate:
    status: str
    record: str
    target_suffix_used_for_routing: bool


@dataclass(frozen=True)
class IdentificationCertificate:
    name: str
    graph: ProtocolGraphAudit
    reference_connected: bool
    graph_sensitivity_components: tuple[int, ...]
    graph_sensitivity_stable: bool
    rank: RankCertificate
    support: SupportCertificate
    geometry: SetGeometryCertificate
    calibration: CalibrationCertificate
    provenance: ProvenanceCertificate
    route: RouteDecision


def _matrix_rank(singular: np.ndarray, shape: tuple[int, int], tolerance: float) -> int:
    if singular.size == 0:
        return 0
    threshold = tolerance * max(shape) * singular[0]
    return int(np.sum(singular > threshold))


def certify_rank(
    design: np.ndarray,
    *,
    bootstrap_samples: int = 200,
    seed: int = 20260723,
    tolerance: float = 1e-10,
    maximum_condition_number: float = 1e8,
    minimum_bootstrap_probability: float = 0.90,
) -> RankCertificate:
    design = np.asarray(design, float)
    if design.ndim != 2:
        raise ValueError("design must be a two-dimensional array")
    n_rows, n_columns = design.shape
    singular = np.linalg.svd(design, compute_uv=False) if design.size else np.array([])
    rank = _matrix_rank(singular, design.shape, tolerance)
    smallest = float(singular[-1]) if singular.size else 0.0
    condition = float(singular[0] / smallest) if smallest > 0 else float("inf")
    rng = np.random.default_rng(seed)
    full_rank = []
    if n_rows and n_columns:
        for _ in range(int(bootstrap_samples)):
            indices = rng.integers(0, n_rows, n_rows)
            sampled = design[indices]
            sample_singular = np.linalg.svd(sampled, compute_uv=False)
            full_rank.append(
                _matrix_rank(sample_singular, sampled.shape, tolerance) == n_columns)
    probability = float(np.mean(full_rank)) if full_rank else 0.0
    stable = (
        rank == n_columns
        and condition <= maximum_condition_number
        and probability >= minimum_bootstrap_probability
    )
    return RankCertificate(
        n_rows=n_rows,
        n_columns=n_columns,
        rank=rank,
        smallest_singular_value=smallest,
        condition_number=condition,
        bootstrap_full_rank_probability=probability,
        stable_full_rank=stable,
    )


def certify_support(
    source: np.ndarray,
    target: np.ndarray,
    *,
    auc_threshold: float = 0.80,
    distance_ratio_threshold: float = 2.0,
    seed: int = 20260723,
) -> SupportCertificate:
    source = np.asarray(source, float)
    target = np.asarray(target, float)
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
        raise ValueError("source and target must be 2D arrays with equal columns")
    if len(source) < 4 or len(target) < 2:
        return SupportCertificate(len(source), len(target), float("nan"),
                                  float("inf"), False)
    features = np.vstack([source, target])
    labels = np.r_[np.zeros(len(source), int), np.ones(len(target), int)]
    folds = min(5, len(source), len(target))
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    classifier = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    probability = cross_val_predict(
        classifier, features, labels, cv=cv, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(labels, probability))

    scaler = StandardScaler().fit(source)
    source_z = scaler.transform(source)
    target_z = scaler.transform(target)
    source_nn = NearestNeighbors(n_neighbors=2).fit(source_z)
    source_distance = source_nn.kneighbors(source_z)[0][:, 1]
    target_nn = NearestNeighbors(n_neighbors=1).fit(source_z)
    target_distance = target_nn.kneighbors(target_z)[0][:, 0]
    denominator = max(float(np.quantile(source_distance, 0.95)), 1e-12)
    ratio = float(np.quantile(target_distance, 0.95) / denominator)
    supported = auc <= auc_threshold and ratio <= distance_ratio_threshold
    return SupportCertificate(
        n_source=len(source), n_target=len(target), classifier_auc=auc,
        target_to_source_distance_ratio=ratio, supported=supported)


def certify_set_geometry(
    n_variables: int,
    *,
    a_ub: np.ndarray | None = None,
    b_ub: np.ndarray | None = None,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
) -> SetGeometryCertificate:
    if n_variables <= 0:
        raise ValueError("n_variables must be positive")
    if bounds is None:
        bounds = [(None, None)] * n_variables
    feasibility = linprog(
        np.zeros(n_variables), A_ub=a_ub, b_ub=b_ub,
        bounds=bounds, method="highs")
    if not feasibility.success:
        return SetGeometryCertificate(False, False, float("nan"), (), ())
    lower, upper = [], []
    for index in range(n_variables):
        objective = np.zeros(n_variables)
        objective[index] = 1.0
        low = linprog(objective, A_ub=a_ub, b_ub=b_ub,
                      bounds=bounds, method="highs")
        high = linprog(-objective, A_ub=a_ub, b_ub=b_ub,
                       bounds=bounds, method="highs")
        if low.status == 3 or high.status == 3:
            return SetGeometryCertificate(True, False, float("inf"), (), ())
        if not low.success or not high.success:
            return SetGeometryCertificate(False, False, float("nan"), (), ())
        lower.append(float(low.fun))
        upper.append(float(-high.fun))
    diameter = float(np.linalg.norm(np.asarray(upper) - np.asarray(lower)))
    return SetGeometryCertificate(True, True, diameter,
                                  tuple(lower), tuple(upper))


def calibrate_certificate(
    units: int, alpha: float, *, exchangeability_declared: bool,
) -> CalibrationCertificate:
    required = minimum_calibration_units(alpha)
    return CalibrationCertificate(
        units=int(units), alpha=float(alpha), required_units=required,
        exchangeability_declared=bool(exchangeability_declared),
        finite_sample_available=(exchangeability_declared and units >= required),
    )


def actionable_width_from_refusal_cost(refusal_cost: float) -> float:
    if refusal_cost < 0:
        raise ValueError("refusal_cost must be non-negative")
    return 2.0 * float(np.sqrt(refusal_cost))


def combine_set_components(
    center: np.ndarray,
    *,
    identification_lower: np.ndarray | float = 0.0,
    identification_upper: np.ndarray | float = 0.0,
    scenario_lower: np.ndarray | float = 0.0,
    scenario_upper: np.ndarray | float = 0.0,
    prediction_radius: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Minkowski-sum distinct uncertainty components exactly once."""
    center = np.asarray(center, float)
    lower = (center + np.asarray(identification_lower, float)
             + np.asarray(scenario_lower, float)
             - np.asarray(prediction_radius, float))
    upper = (center + np.asarray(identification_upper, float)
             + np.asarray(scenario_upper, float)
             + np.asarray(prediction_radius, float))
    if np.any(lower > upper):
        raise ValueError("combined set has a lower endpoint above its upper endpoint")
    return lower, upper


def grouped_conformal_radius(
    scores: Sequence[float], groups: Sequence[Hashable], target_group: Hashable,
    *, alpha: float,
) -> tuple[float, CalibrationCertificate]:
    scores = np.asarray(scores, float)
    groups = np.asarray(groups, object)
    selected = scores[(groups == target_group) & np.isfinite(scores)]
    certificate = calibrate_certificate(
        len(selected), alpha, exchangeability_declared=True)
    if not certificate.finite_sample_available:
        return float("inf"), certificate
    order = int(np.ceil((len(selected) + 1) * (1.0 - alpha)))
    radius = float(np.partition(selected, order - 1)[order - 1])
    return radius, certificate


def build_identification_certificate(
    *,
    name: str,
    edges: Iterable[tuple[Hashable, Hashable]],
    reference_protocol: Hashable,
    augmented_design: np.ndarray,
    source_support: np.ndarray,
    target_support: np.ndarray,
    geometry: SetGeometryCertificate,
    graph_sensitivity_edges: Mapping[Hashable, Iterable[tuple[Hashable, Hashable]]]
        | None = None,
    state_origin_fixed: bool,
    state_scale_fixed: bool,
    bridge_family_fixed: bool,
    transition_identified: bool,
    future_controls_known: bool,
    scenario_set_declared: bool,
    calibration_units: int,
    alpha: float,
    exchangeability_declared: bool,
    provenance_status: str,
    provenance_record: str,
    target_suffix_used_for_routing: bool = False,
    maximum_action_width: float | None = None,
    bridge_compatible: bool = True,
    bridge_transition_separated: bool = True,
    rank_bootstrap_samples: int = 200,
    seed: int = 20260723,
) -> IdentificationCertificate:
    graph = audit_protocol_graph(edges)
    reference_component = graph.component_by_protocol.get(reference_protocol)
    reference_connected = (
        reference_component is not None and graph.n_components == 1)
    sensitivity = []
    if graph_sensitivity_edges:
        for sensitivity_edges in graph_sensitivity_edges.values():
            sensitivity.append(audit_protocol_graph(sensitivity_edges).n_components)
    else:
        sensitivity.append(graph.n_components)
    graph_stable = len(set(sensitivity)) == 1
    rank = certify_rank(
        augmented_design, bootstrap_samples=rank_bootstrap_samples, seed=seed)
    support = certify_support(source_support, target_support, seed=seed)
    calibration = calibrate_certificate(
        calibration_units, alpha,
        exchangeability_declared=exchangeability_declared)
    provenance = ProvenanceCertificate(
        provenance_status, provenance_record, target_suffix_used_for_routing)
    request = IdentificationRequest(
        name=name,
        state_origin_fixed=state_origin_fixed,
        state_scale_fixed=state_scale_fixed,
        bridge_reference_connected=reference_connected and graph_stable,
        transition_supported=support.supported,
        future_controls_known=future_controls_known,
        bounded_transition_class=geometry.bounded,
        bounded_bridge_class=geometry.bounded,
        scenario_set_declared=scenario_set_declared,
        calibration_units=calibration_units,
        alpha=alpha,
        identified_set_width=geometry.diameter,
        maximum_action_width=maximum_action_width,
        identified_set_nonempty=geometry.nonempty,
        bridge_family_fixed=bridge_family_fixed,
        observation_design_full_rank=rank.stable_full_rank,
        transition_identified=transition_identified,
        bridge_compatible=bridge_compatible,
        bridge_transition_separated=bridge_transition_separated,
        calibration_assumptions_hold=(
            exchangeability_declared and not target_suffix_used_for_routing),
    )
    route = IdentificationRouter().route(request)
    return IdentificationCertificate(
        name=name, graph=graph, reference_connected=reference_connected,
        graph_sensitivity_components=tuple(sensitivity),
        graph_sensitivity_stable=graph_stable, rank=rank, support=support,
        geometry=geometry, calibration=calibration, provenance=provenance,
        route=route)


def bootstrap_route_stability(
    certificate_builder,
    n_bootstrap: int = 200,
    *,
    seed: int = 20260723,
) -> dict[OutputMode, float]:
    """Evaluate a caller-supplied bootstrap certificate builder."""
    rng = np.random.default_rng(seed)
    counts = {mode: 0 for mode in OutputMode}
    for _ in range(int(n_bootstrap)):
        certificate = certificate_builder(rng)
        counts[certificate.route.mode] += 1
    return {mode: count / n_bootstrap for mode, count in counts.items()}
