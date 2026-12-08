import numpy as np

from drift.identification_certificate import (
    actionable_width_from_refusal_cost,
    build_identification_certificate,
    certify_rank,
    certify_set_geometry,
    combine_set_components,
    grouped_conformal_radius,
)
from drift.identification_router import OutputMode, SetKind


def test_rank_certificate_detects_full_and_deficient_designs():
    rng = np.random.default_rng(4)
    design = rng.normal(size=(120, 5))
    full = certify_rank(design, bootstrap_samples=30, seed=2)
    assert full.stable_full_rank
    deficient = certify_rank(
        np.c_[design[:, :4], design[:, 0]], bootstrap_samples=30, seed=2)
    assert deficient.rank == 4
    assert not deficient.stable_full_rank


def test_geometry_set_composition_and_grouped_calibration():
    geometry = certify_set_geometry(2, bounds=[(-1, 2), (0, 3)])
    assert geometry.nonempty and geometry.bounded
    assert np.isclose(geometry.diameter, np.sqrt(18))
    lower, upper = combine_set_components(
        np.array([2.0]), identification_lower=-0.2,
        identification_upper=0.3, scenario_lower=-0.4,
        scenario_upper=0.5, prediction_radius=0.1)
    assert np.allclose(lower, [1.3])
    assert np.allclose(upper, [2.9])
    radius, calibration = grouped_conformal_radius(
        np.arange(10.0), ["a"] * 9 + ["b"], "a", alpha=0.1)
    assert calibration.finite_sample_available
    assert np.isfinite(radius)
    radius, calibration = grouped_conformal_radius(
        np.arange(10.0), ["a"] * 9 + ["b"], "b", alpha=0.1)
    assert not calibration.finite_sample_available
    assert np.isinf(radius)
    assert actionable_width_from_refusal_cost(4.0) == 4.0


def test_computable_certificate_routes_and_labels_set_semantics():
    rng = np.random.default_rng(7)
    source = rng.normal(size=(80, 3))
    target = rng.normal(size=(30, 3))
    design = rng.normal(size=(100, 4))
    geometry = certify_set_geometry(1, bounds=[(-0.5, 0.5)])
    point = build_identification_certificate(
        name="point", edges=[("u1", "p0"), ("u1", "p1"), ("u2", "p1")],
        reference_protocol="p0", augmented_design=design,
        source_support=source, target_support=target, geometry=geometry,
        state_origin_fixed=True, state_scale_fixed=True,
        bridge_family_fixed=True, transition_identified=True,
        future_controls_known=True, scenario_set_declared=False,
        calibration_units=9, alpha=0.1, exchangeability_declared=True,
        provenance_status="controlled", provenance_record="unit-test",
        rank_bootstrap_samples=30)
    assert point.route.mode is OutputMode.POINT

    scenario = build_identification_certificate(
        name="scenario", edges=[("u1", "p0"), ("u1", "p1"), ("u2", "p1")],
        reference_protocol="p0", augmented_design=design,
        source_support=source, target_support=target, geometry=geometry,
        state_origin_fixed=True, state_scale_fixed=True,
        bridge_family_fixed=True, transition_identified=True,
        future_controls_known=False, scenario_set_declared=True,
        calibration_units=9, alpha=0.1, exchangeability_declared=True,
        provenance_status="controlled", provenance_record="unit-test",
        rank_bootstrap_samples=30)
    assert scenario.route.mode is OutputMode.SET
    assert SetKind.SCENARIO in scenario.route.set_kinds
    assert SetKind.PREDICTION in scenario.route.set_kinds

    undercalibrated = build_identification_certificate(
        name="prediction-set",
        edges=[("u1", "p0"), ("u1", "p1"), ("u2", "p1")],
        reference_protocol="p0", augmented_design=design,
        source_support=source, target_support=target, geometry=geometry,
        state_origin_fixed=True, state_scale_fixed=True,
        bridge_family_fixed=True, transition_identified=True,
        future_controls_known=True, scenario_set_declared=False,
        calibration_units=2, alpha=0.1, exchangeability_declared=True,
        provenance_status="controlled", provenance_record="unit-test",
        rank_bootstrap_samples=30)
    assert undercalibrated.route.mode is OutputMode.SET
    assert SetKind.PREDICTION in undercalibrated.route.set_kinds


def test_empirically_incompatible_fixed_bridge_cannot_route_to_point():
    rng = np.random.default_rng(17)
    geometry = certify_set_geometry(1, bounds=[(-0.5, 0.5)])
    certificate = build_identification_certificate(
        name="misspecified-bridge",
        edges=[("u1", "p0"), ("u1", "p1"), ("u2", "p1")],
        reference_protocol="p0", augmented_design=rng.normal(size=(100, 4)),
        source_support=rng.normal(size=(80, 3)),
        target_support=rng.normal(size=(30, 3)), geometry=geometry,
        state_origin_fixed=True, state_scale_fixed=True,
        bridge_family_fixed=True, bridge_compatible=False,
        transition_identified=True, future_controls_known=True,
        scenario_set_declared=False, calibration_units=9, alpha=0.1,
        exchangeability_declared=True, provenance_status="controlled",
        provenance_record="unit-test", rank_bootstrap_samples=30)
    assert certificate.route.mode is OutputMode.SET
    assert SetKind.IDENTIFICATION in certificate.route.set_kinds


def test_unseparated_bridge_transition_reparameterization_routes_to_set():
    rng = np.random.default_rng(23)
    certificate = build_identification_certificate(
        name="unseparated", edges=[("u1", "p0"), ("u1", "p1"), ("u2", "p1")],
        reference_protocol="p0", augmented_design=rng.normal(size=(100, 4)),
        source_support=rng.normal(size=(80, 3)),
        target_support=rng.normal(size=(30, 3)),
        geometry=certify_set_geometry(1, bounds=[(-0.5, 0.5)]),
        state_origin_fixed=True, state_scale_fixed=True,
        bridge_family_fixed=True, bridge_compatible=True,
        bridge_transition_separated=False, transition_identified=True,
        future_controls_known=True, scenario_set_declared=False,
        calibration_units=9, alpha=0.1, exchangeability_declared=True,
        provenance_status="controlled", provenance_record="unit-test",
        rank_bootstrap_samples=30)
    assert certificate.route.mode is OutputMode.SET
    assert SetKind.IDENTIFICATION in certificate.route.set_kinds
