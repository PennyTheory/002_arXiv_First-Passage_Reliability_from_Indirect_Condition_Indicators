import numpy as np

from drift.estimand_identification import (
    Estimand, EstimandRequest, build_estimand_certificate,
    certify_candidate_projection, certify_linear_projection,
    certify_local_invariance, quadratic_gauge_candidates,
)
from drift.identification_router import OutputMode, SetKind


def _request(estimand, **updates):
    values = dict(
        name=str(estimand), estimand=estimand, horizon=20,
        future_controls_known=True, calibration_units=9, alpha=0.1,
        transition_supported=True, provenance_valid=True,
        state_origin_fixed=True, state_scale_fixed=True,
        reference_protocol_connected=True, knee_precursor_observed=True,
        knee_hazard_family_identified=True)
    values.update(updates)
    return EstimandRequest(**values)


def test_quadratic_gauge_preserves_observation_but_changes_latent_estimand():
    latent = np.linspace(0.0, 1.2, 30)
    paths, bridge = quadratic_gauge_candidates(
        latent, original_quadratic=0.35,
        candidate_quadratics=[0.0, 0.2, 0.35, 0.8])
    assert np.max(np.ptp(bridge, axis=0)) < 1e-12
    assert np.max(np.ptp(paths, axis=0)) > 0.1

    observed_projection = certify_candidate_projection(
        bridge, exact=True, method="quadratic gauge witness")
    latent_projection = certify_candidate_projection(
        paths, exact=True, method="quadratic gauge witness")
    observed = build_estimand_certificate(
        _request(Estimand.OBSERVED_Y_KNOWN_PROTOCOL), observed_projection)
    latent_result = build_estimand_certificate(
        _request(Estimand.LATENT_STATE), latent_projection)
    assert observed.route.mode is OutputMode.POINT
    assert latent_result.route.mode is OutputMode.SET
    assert SetKind.IDENTIFICATION in latent_result.route.set_kinds


def test_local_nullspace_distinguishes_observed_and_latent_functionals():
    # theta=(q,z); observable H_q(z). Its local fiber changes q and z jointly.
    observed_map = lambda theta: np.array([theta[1] + theta[0] * theta[1] ** 2])
    observed = certify_local_invariance(
        observed_map, observed_map, [0.35, 0.8], bootstrap_samples=20)
    latent = certify_local_invariance(
        observed_map, lambda theta: np.array([theta[1]]),
        [0.35, 0.8], bootstrap_samples=20)
    assert observed.locally_invariant
    assert not latent.locally_invariant


def test_estimand_specific_graph_and_future_control_routes():
    singleton = certify_candidate_projection(
        [[1.0], [1.0]], exact=True, method="exact witness")
    interval = certify_candidate_projection(
        [[0.8], [1.2]], exact=True, method="exact witness")
    same_protocol = build_estimand_certificate(
        _request(Estimand.OBSERVED_Y_KNOWN_PROTOCOL,
                 reference_protocol_connected=False), singleton)
    reference = build_estimand_certificate(
        _request(Estimand.REFERENCE_PROTOCOL_Y,
                 reference_protocol_connected=False), interval)
    bounded = build_estimand_certificate(
        _request(Estimand.OBSERVED_Y_UNKNOWN_CONTROL,
                 future_controls_known=False,
                 bounded_scenario_declared=True), interval)
    unbounded_projection = type(interval)(
        True, False, (), (), float("inf"), float("inf"), True,
        "unbounded witness", "unbounded", None)
    unbounded = build_estimand_certificate(
        _request(Estimand.OBSERVED_Y_UNKNOWN_CONTROL,
                 future_controls_known=False,
                 bounded_scenario_declared=False), unbounded_projection)
    assert same_protocol.route.mode is OutputMode.POINT
    assert reference.route.mode is OutputMode.SET
    assert bounded.route.mode is OutputMode.SET
    assert SetKind.SCENARIO in bounded.route.set_kinds
    assert unbounded.route.mode is OutputMode.REFUSE


def test_knee_hazard_and_exact_time_route_differently_without_precursor():
    singleton = certify_candidate_projection(
        [[0.2], [0.2]], exact=True, method="identified hazard")
    hazard = build_estimand_certificate(
        _request(Estimand.KNEE_HAZARD,
                 knee_hazard_family_identified=True,
                 knee_precursor_observed=False), singleton)
    time_set = certify_candidate_projection(
        [[55.0], [75.0]], exact=True, method="unheralded knee witness")
    knee_time = build_estimand_certificate(
        _request(Estimand.KNEE_TIME,
                 knee_precursor_observed=False), time_set)
    assert hazard.route.mode is OutputMode.POINT
    assert knee_time.route.mode is OutputMode.SET


def test_linear_projection_is_not_wider_than_naive_parameter_box():
    # x+y=1 removes a nuisance direction that the naive box propagates.
    projected = certify_linear_projection(
        np.array([[1.0, 1.0], [1.0, -1.0]]), [0.0, 0.0],
        a_eq=np.array([[1.0, 1.0]]), b_eq=np.array([1.0]),
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        naive_bounds=[(0.0, 1.0), (0.0, 1.0)])
    assert projected.bounded and projected.nonempty
    assert projected.diameter <= projected.naive_outer_diameter + 1e-12
    assert np.isclose(projected.lower[0], projected.upper[0])


def test_local_full_rank_does_not_hide_a_disconnected_global_alias():
    # M(theta)=theta^2 is locally invertible at +1, but -1 is a disconnected
    # observational alias that changes T(theta)=theta.
    local = certify_local_invariance(
        lambda theta: np.array([theta[0] ** 2]),
        lambda theta: np.array([theta[0]]), [1.0], bootstrap_samples=20)
    assert local.locally_invariant
    assert local.nullity == 0

    global_projection = certify_candidate_projection(
        [[-1.0], [1.0]], exact=True,
        method="disconnected sign-alias projection")
    certificate = build_estimand_certificate(
        _request(Estimand.LATENT_STATE), global_projection, local=local)
    assert certificate.route.mode is OutputMode.SET
    assert certificate.projection.maximum_coordinate_width == 2.0


def test_suffix_mutation_cannot_change_prefix_only_certificate():
    prefix = np.linspace(0.0, 1.0, 10)

    def make_certificate(full_observation):
        # The closure intentionally captures only the legally observed prefix.
        observed_prefix = np.asarray(full_observation[:10]).copy()
        observation_map = lambda theta: observed_prefix * theta[0]
        local = certify_local_invariance(
            observation_map, observation_map, [1.0], bootstrap_samples=10)
        projection = certify_candidate_projection(
            [observed_prefix, observed_prefix], exact=True,
            method="prefix-only mutation test")
        return build_estimand_certificate(
            _request(Estimand.OBSERVED_Y_KNOWN_PROTOCOL),
            projection, local=local)

    first = make_certificate(np.r_[prefix, np.zeros(20)])
    second = make_certificate(np.r_[prefix, np.full(20, 999.0)])
    assert first.route == second.route
    assert first.projection == second.projection
