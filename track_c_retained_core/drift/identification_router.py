"""Identification-aware output routing for protocol-shifted trajectories.

The router is deliberately model-agnostic.  It does not turn a support test into
an accuracy guarantee; it decides which estimand is justified by the declared
state anchors, protocol graph, transition support, calibration budget, and
bounded structural/scenario classes.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum
from math import ceil
from typing import Hashable, Iterable


class OutputMode(str, Enum):
    POINT = "POINT"
    SET = "SET"
    REFUSE = "REFUSE"


class SetKind(str, Enum):
    IDENTIFICATION = "ID_SET"
    SCENARIO = "SCENARIO_SET"
    PREDICTION = "PREDICTION_SET"


def minimum_calibration_units(alpha: float) -> int:
    """Minimum calibration paths needed for a finite split-conformal quantile."""
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between zero and one")
    return max(1, ceil(1.0 / alpha) - 1)


@dataclass(frozen=True)
class IdentificationRequest:
    name: str
    state_origin_fixed: bool
    state_scale_fixed: bool
    bridge_reference_connected: bool
    transition_supported: bool
    future_controls_known: bool
    bounded_transition_class: bool = False
    bounded_bridge_class: bool = False
    scenario_set_declared: bool = False
    calibration_units: int = 0
    alpha: float = 0.10
    require_finite_sample_calibration: bool = True
    identified_set_width: float | None = None
    maximum_action_width: float | None = None
    identified_set_nonempty: bool = True
    bridge_family_fixed: bool = True
    observation_design_full_rank: bool = True
    transition_identified: bool = True
    calibration_assumptions_hold: bool = True
    bridge_compatible: bool = True
    bridge_transition_separated: bool = True


@dataclass(frozen=True)
class RouteDecision:
    mode: OutputMode
    point_identified: bool
    finite_sample_calibrated: bool
    finite_set_available: bool
    reasons: tuple[str, ...]
    set_kinds: tuple[SetKind, ...] = ()


class IdentificationRouter:
    """Route a prediction request to a point, finite set, or refusal."""

    def route(self, request: IdentificationRequest) -> RouteDecision:
        required = minimum_calibration_units(request.alpha)
        calibrated = (
            not request.require_finite_sample_calibration
            or (
                request.calibration_assumptions_hold
                and request.calibration_units >= required
            )
        )
        point_conditions = {
            "latent origin is not anchored": request.state_origin_fixed,
            "latent scale is not anchored": request.state_scale_fixed,
            "observation bridge family is unrestricted": request.bridge_family_fixed,
            "declared observation bridge is empirically incompatible":
                request.bridge_compatible,
            "bridge parameters and transition reparameterization are not separated":
                request.bridge_transition_separated,
            "reference protocol is disconnected": request.bridge_reference_connected,
            "augmented observation design is rank deficient":
                request.observation_design_full_rank,
            "target transition law is not identified": request.transition_identified,
            "target transition is outside declared support": request.transition_supported,
            "future controls are unspecified": request.future_controls_known,
        }
        point_identified = all(point_conditions.values())
        if point_identified and calibrated:
            return RouteDecision(
                mode=OutputMode.POINT,
                point_identified=True,
                finite_sample_calibrated=True,
                finite_set_available=True,
                reasons=("all point-identification and calibration conditions hold",),
                set_kinds=(),
            )

        reasons = [message for message, satisfied in point_conditions.items()
                   if not satisfied]
        if not calibrated:
            if not request.calibration_assumptions_hold:
                reasons.append("declared finite-sample calibration assumptions do not hold")
            if request.calibration_units < required:
                reasons.append(
                    f"calibration budget {request.calibration_units} is below {required}"
                )

        controls_bounded = (
            request.future_controls_known or request.scenario_set_declared
        )
        finite_set = (
            request.identified_set_nonempty
            and request.bounded_transition_class
            and request.bounded_bridge_class
            and controls_bounded
        )
        too_wide = (
            finite_set
            and request.identified_set_width is not None
            and request.maximum_action_width is not None
            and request.identified_set_width > request.maximum_action_width
        )
        if finite_set and not too_wide:
            identification_messages = set(point_conditions)
            set_kinds = []
            if any(reason in identification_messages for reason in reasons):
                set_kinds.append(SetKind.IDENTIFICATION)
            if not request.future_controls_known and request.scenario_set_declared:
                set_kinds.append(SetKind.SCENARIO)
            if request.require_finite_sample_calibration:
                set_kinds.append(SetKind.PREDICTION)
            reasons.append("a nonempty bounded identification/scenario set remains")
            return RouteDecision(
                mode=OutputMode.SET,
                point_identified=point_identified,
                finite_sample_calibrated=calibrated,
                finite_set_available=True,
                reasons=tuple(reasons),
                set_kinds=tuple(set_kinds),
            )

        if not request.identified_set_nonempty:
            reasons.append("the declared structural class is empty")
        if not request.bounded_transition_class:
            reasons.append("the transition class is unbounded")
        if not request.bounded_bridge_class:
            reasons.append("the observation bridge class is unbounded")
        if not controls_bounded:
            reasons.append("no bounded future-control scenario set was supplied")
        if too_wide:
            reasons.append(
                f"identified width {request.identified_set_width:.6g} exceeds "
                f"action limit {request.maximum_action_width:.6g}"
            )
        return RouteDecision(
            mode=OutputMode.REFUSE,
            point_identified=point_identified,
            finite_sample_calibrated=calibrated,
            finite_set_available=finite_set,
            reasons=tuple(dict.fromkeys(reasons)),
            set_kinds=(),
        )


@dataclass(frozen=True)
class ProtocolGraphAudit:
    n_units: int
    n_protocols: int
    n_edges: int
    n_components: int
    incidence_rank: int
    component_by_unit: dict[Hashable, int]
    component_by_protocol: dict[Hashable, int]


def audit_protocol_graph(
    edges: Iterable[tuple[Hashable, Hashable]],
) -> ProtocolGraphAudit:
    """Audit connected components and the rank of a bipartite incidence design."""
    edge_list = list(dict.fromkeys(edges))
    units = sorted({unit for unit, _ in edge_list}, key=str)
    protocols = sorted({protocol for _, protocol in edge_list}, key=str)
    adjacency: dict[tuple[str, Hashable], set[tuple[str, Hashable]]] = defaultdict(set)
    for unit, protocol in edge_list:
        u = ("unit", unit)
        p = ("protocol", protocol)
        adjacency[u].add(p)
        adjacency[p].add(u)
    component_by_unit: dict[Hashable, int] = {}
    component_by_protocol: dict[Hashable, int] = {}
    seen: set[tuple[str, Hashable]] = set()
    components = 0
    for node in [("unit", value) for value in units] + [
            ("protocol", value) for value in protocols]:
        if node in seen:
            continue
        queue = deque([node])
        seen.add(node)
        while queue:
            kind, value = queue.popleft()
            current = (kind, value)
            if kind == "unit":
                component_by_unit[value] = components
            else:
                component_by_protocol[value] = components
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        components += 1
    rank = len(units) + len(protocols) - components
    return ProtocolGraphAudit(
        n_units=len(units), n_protocols=len(protocols),
        n_edges=len(edge_list), n_components=components,
        incidence_rank=rank, component_by_unit=component_by_unit,
        component_by_protocol=component_by_protocol,
    )


@dataclass(frozen=True)
class JointGaugeAudit:
    graph: ProtocolGraphAudit
    additive_component_gauges: int
    unremoved_additive_gauges: int
    latent_location_gauges: int
    latent_scale_gauges: int
    nonlinear_reparameterization_gauge: bool
    transition_identified: bool
    augmented_design_full_rank: bool
    jointly_point_identified: bool


def audit_joint_gauges(
    edges: Iterable[tuple[Hashable, Hashable]],
    *,
    state_origins_fixed: bool,
    state_scale_fixed: bool,
    bridge_family_fixed: bool,
    transition_identified: bool,
    augmented_design_full_rank: bool,
    reference_protocol: Hashable | None = None,
) -> JointGaugeAudit:
    """Count unavoidable gauges in an affine latent-state observation bridge.

    Component shifts remain until every component is tied to a reference.  A
    missing state origin creates one location gauge per unit; a missing global
    state scale creates a positive scale gauge.  If the bridge family is not
    fixed, arbitrary increasing reparameterizations remain possible and cannot
    be summarized by a finite-dimensional rank count.
    """
    graph = audit_protocol_graph(edges)
    location = 0 if state_origins_fixed else graph.n_units
    scale = 0 if state_scale_fixed else 1
    nonlinear = not bridge_family_fixed
    reference_fixed = int(
        reference_protocol is not None
        and reference_protocol in graph.component_by_protocol
    )
    unremoved_additive = graph.n_components - reference_fixed
    identified = (
        graph.n_units > 0
        and graph.n_protocols > 0
        and unremoved_additive == 0
        and state_origins_fixed
        and state_scale_fixed
        and bridge_family_fixed
        and transition_identified
        and augmented_design_full_rank
    )
    return JointGaugeAudit(
        graph=graph,
        additive_component_gauges=graph.n_components,
        unremoved_additive_gauges=unremoved_additive,
        latent_location_gauges=location,
        latent_scale_gauges=scale,
        nonlinear_reparameterization_gauge=nonlinear,
        transition_identified=transition_identified,
        augmented_design_full_rank=augmented_design_full_rank,
        jointly_point_identified=identified,
    )
