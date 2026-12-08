import numpy as np

from drift.identification_router import OutputMode
from drift.router_baselines import (
    RoutingCase, baseline_decisions, mahalanobis_scores,
    summarize_routing_policy,
)


def test_mahalanobis_and_baseline_routes_are_source_only_and_finite():
    rng = np.random.default_rng(5)
    source = rng.normal(size=(30, 3))
    target = np.vstack([rng.normal(size=(2, 3)), np.full((1, 3), 20.0)])
    score, threshold = mahalanobis_scores(source, target)
    assert np.isfinite(score).all() and np.isfinite(threshold)
    assert score[-1] > threshold
    routes = baseline_decisions(
        ensemble_variance=[0.1, 2.0, 0.2], ensemble_threshold=1.0,
        ood_score=score, ood_threshold=threshold,
        conformal_available=[True, False, True],
        estimated_risk=[0.1, 0.2, 2.0], risk_threshold=0.5)
    assert routes["Always POINT"] == (OutputMode.POINT,) * 3
    assert routes["Conformal only"][1] is OutputMode.REFUSE
    assert routes["Mahalanobis OOD"][-1] is OutputMode.REFUSE


def test_router_metrics_penalize_unsafe_point_acceptance():
    cases = [
        RoutingCase("p", OutputMode.POINT, 0.1, True, 0.2),
        RoutingCase("s", OutputMode.SET, 1.0, True, 0.5),
        RoutingCase("r", OutputMode.REFUSE, 4.0, False, 2.0),
    ]
    result = summarize_routing_policy(
        "always", cases, [OutputMode.POINT] * 3)
    assert np.isclose(result["invalid_point_rate"], 2 / 3)
    assert result["unsafe_acceptance_rate"] == 1.0
    assert result["decision_regret"] == 1.0
