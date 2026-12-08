from __future__ import annotations

import math

import pytest

from threshold_reliability.model import (
    IssueContext, bridge, candidate_bounds, choose_action, failure_probability,
    frechet_outer, inverse_bridge,
)


@pytest.mark.parametrize("curvature", [0.0, 0.25, 0.75])
@pytest.mark.parametrize("state", [0.0, 0.2, 1.0, 2.0])
def test_quadratic_gauge_is_exact(curvature, state):
    assert inverse_bridge(bridge(state, curvature), curvature) == pytest.approx(
        state, abs=1e-12)


def test_observed_and_equivariant_events_match_but_fixed_proxy_can_differ():
    base_state, threshold, curvature = 1.1, 1.0, 0.75
    transformed = inverse_bridge(base_state, curvature)
    assert (base_state >= threshold) == (
        transformed >= inverse_bridge(threshold, curvature))
    assert (base_state >= threshold) == (bridge(transformed, curvature) >= threshold)
    assert (transformed >= threshold) is False


def test_prefix_compatible_dynamics_can_span_zero_to_one():
    common = dict(
        initial_state=0.0, horizon=1, threshold=1.0,
        shock_probability=0.0, shock_size=0.0, action_multiplier=1.0,
    )
    assert failure_probability(drift=0.0, **common) == 0.0
    assert failure_probability(drift=1.0, **common) == 1.0


def test_correct_frechet_outer_direction_and_boundaries():
    assert frechet_outer((0.9, 0.9), (0.9, 0.9)) == pytest.approx((0.8, 0.9))
    assert 0.8 <= 0.81 <= 0.9
    assert frechet_outer((0.0, 0.2), (0.0, 0.3)) == (0.0, 0.2)
    with pytest.raises(ValueError):
        frechet_outer((0.8, 0.2), (0.4, 0.5))


def test_registered_shock_tail_hand_value(registry):
    value = failure_probability(
        initial_state=registry.get("simulation.initial_state"),
        drift=registry.get("simulation.slow_drift"),
        horizon=registry.get("simulation.horizon"),
        threshold=registry.get("simulation.threshold"),
        shock_probability=registry.get("simulation.shock_probability"),
        shock_size=registry.get("simulation.shock_size"),
        action_multiplier=1.0,
    )
    assert value == pytest.approx(0.016859337635652, abs=1e-15)


def _decision(registry, drifts, semantics="LATENT_EQUIVARIANT"):
    context = IssueContext(
        physical_unit="witness", role="EVALUATION",
        threshold_semantics=semantics, candidate_drifts=tuple(drifts),
        candidate_curvatures=tuple(registry.get("simulation.bridge_curvatures")),
        horizon=registry.get("simulation.horizon"),
    )
    costs = {
        action: registry.get(f"decision.cost_{action.lower()}")
        for action in ("CONTINUE", "DERATE", "STOP", "REFUSE")
    }
    return choose_action(
        context=context, initial_state=registry.get("simulation.initial_state"),
        threshold=registry.get("simulation.threshold"),
        shock_probability=registry.get("simulation.shock_probability"),
        shock_size=registry.get("simulation.shock_size"),
        alpha=registry.get("decision.alpha"),
        derate_multiplier=registry.get("simulation.derate_multiplier"),
        costs=costs, failure_cost=registry.get("decision.failure_cost"),
    )


def test_all_actions_are_reachable_under_legal_scenarios(registry):
    slow = registry.get("simulation.slow_drift")
    fast = registry.get("simulation.fast_drift")
    extreme = registry.get("simulation.extreme_drift")
    assert _decision(registry, (slow,))["action"] == "CONTINUE"
    assert _decision(registry, (slow, fast))["action"] == "DERATE"
    assert _decision(registry, (extreme,))["action"] == "STOP"
    assert _decision(registry, (slow,), "NONE")["action"] == "REFUSE"
    assert _decision(registry, (slow,), "NONE")["fallback"] == "STOP"


def test_candidate_projection_changes_with_proxy_curvature(registry):
    common = dict(
        drifts=(registry.get("simulation.slow_drift"),),
        initial_state=registry.get("simulation.initial_state"),
        horizon=registry.get("simulation.horizon"),
        threshold=registry.get("simulation.threshold"),
        shock_probability=registry.get("simulation.shock_probability"),
        shock_size=registry.get("simulation.shock_size"), action_multiplier=1.0,
    )
    point = candidate_bounds(curvatures=(0.25,), semantics="PHYSICAL_PROXY", **common)
    wider = candidate_bounds(
        curvatures=tuple(registry.get("simulation.bridge_curvatures")),
        semantics="PHYSICAL_PROXY", **common)
    assert wider[0] <= point[0] <= point[1] <= wider[1]
    assert wider[1] > wider[0]

