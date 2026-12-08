import pytest

from drift.identification_router import (
    IdentificationRequest,
    IdentificationRouter,
    OutputMode,
    audit_joint_gauges,
    audit_protocol_graph,
    minimum_calibration_units,
)


def _request(**updates):
    values = dict(
        name="test", state_origin_fixed=True, state_scale_fixed=True,
        bridge_reference_connected=True, transition_supported=True,
        future_controls_known=True, bounded_transition_class=True,
        bounded_bridge_class=True, calibration_units=9, alpha=0.10,
    )
    values.update(updates)
    return IdentificationRequest(**values)


def test_calibration_budget_matches_split_conformal_order_statistic():
    assert minimum_calibration_units(0.10) == 9
    assert minimum_calibration_units(0.05) == 19
    with pytest.raises(ValueError):
        minimum_calibration_units(0.0)


def test_router_distinguishes_point_set_and_refusal():
    router = IdentificationRouter()
    assert router.route(_request()).mode is OutputMode.POINT
    bounded = _request(
        bridge_reference_connected=False, scenario_set_declared=True)
    assert router.route(bounded).mode is OutputMode.SET
    unsupported = _request(
        transition_supported=False, bounded_transition_class=False)
    assert router.route(unsupported).mode is OutputMode.REFUSE
    too_wide = _request(
        state_scale_fixed=False, identified_set_width=3.0,
        maximum_action_width=1.0)
    assert router.route(too_wide).mode is OutputMode.REFUSE
    assert router.route(_request(bridge_family_fixed=False)).mode is OutputMode.SET
    assert router.route(
        _request(observation_design_full_rank=False)).mode is OutputMode.SET
    assert router.route(
        _request(calibration_assumptions_hold=False)).mode is OutputMode.SET


def test_graph_rank_and_joint_gauges_separate_connectivity_from_state_scale():
    connected = [("u1", "p0"), ("u1", "p1"), ("u2", "p1")]
    graph = audit_protocol_graph(connected)
    assert graph.n_components == 1
    assert graph.incidence_rank == graph.n_units + graph.n_protocols - 1
    unscaled = audit_joint_gauges(
        connected, state_origins_fixed=True, state_scale_fixed=False,
        bridge_family_fixed=True, transition_identified=True,
        augmented_design_full_rank=True, reference_protocol="p0")
    assert unscaled.graph.n_components == 1
    assert unscaled.latent_scale_gauges == 1
    assert not unscaled.jointly_point_identified
    identified = audit_joint_gauges(
        connected, state_origins_fixed=True, state_scale_fixed=True,
        bridge_family_fixed=True, transition_identified=True,
        augmented_design_full_rank=True, reference_protocol="p0")
    assert identified.jointly_point_identified
    rank_deficient = audit_joint_gauges(
        connected, state_origins_fixed=True, state_scale_fixed=True,
        bridge_family_fixed=True, transition_identified=True,
        augmented_design_full_rank=False, reference_protocol="p0")
    assert not rank_deficient.jointly_point_identified
    empty = audit_joint_gauges(
        [], state_origins_fixed=True, state_scale_fixed=True,
        bridge_family_fixed=True, transition_identified=True,
        augmented_design_full_rank=True)
    assert not empty.jointly_point_identified


def test_disconnected_graph_retains_one_additive_gauge_per_component():
    edges = [("u1", "p0"), ("u2", "p1")]
    audit = audit_joint_gauges(
        edges, state_origins_fixed=False, state_scale_fixed=False,
        bridge_family_fixed=False, transition_identified=False,
        augmented_design_full_rank=False)
    assert audit.graph.n_components == 2
    assert audit.additive_component_gauges == 2
    assert audit.unremoved_additive_gauges == 2
    assert audit.latent_location_gauges == 2
    assert audit.latent_scale_gauges == 1
    assert audit.nonlinear_reparameterization_gauge
