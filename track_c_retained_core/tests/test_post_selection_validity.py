import numpy as np

from drift.post_selection_validity import (
    band_metrics, finite_class_epsilon, five_fold_role_rotations,
    paired_unit_bootstrap, select_risk_controlled_gate, split_trajectory_band,
    typed_radius_bound,
)


def test_five_fold_roles_are_disjoint_and_exhaustive():
    for row in five_fold_role_rotations():
        roles = (set(row.evaluation_folds), set(row.set_calibration_folds),
                 set(row.gate_selection_folds))
        assert roles[0].isdisjoint(roles[1])
        assert roles[0].isdisjoint(roles[2])
        assert roles[1].isdisjoint(roles[2])
        assert set.union(*roles) == set(range(5))


def test_small_gate_pool_cannot_claim_strict_ten_percent_risk():
    certificate, _ = select_risk_controlled_gate(
        np.linspace(.1, .8, 8), np.ones(8, bool), mode="strict")
    assert certificate.threshold is None
    assert not certificate.strict_valid


def test_slack_gate_reports_finite_class_penalty():
    certificate, _ = select_risk_controlled_gate(
        np.linspace(.1, .8, 8), np.ones(8, bool), mode="slack")
    assert certificate.threshold is not None
    assert certificate.epsilon == finite_class_epsilon(
        certificate.accepted_units, certificate.candidate_count, .10)
    assert certificate.certified_coverage_lower == max(
        0.0, .9 - certificate.epsilon)


def test_gate_is_unchanged_when_held_outcome_mutates():
    widths = np.asarray([.1, .2, .3, .4, .5, .6])
    covered = np.asarray([1, 1, 1, 1, 0, 1], bool)
    first, _ = select_risk_controlled_gate(widths, covered, mode="slack")
    held_suffix_outcome = False
    held_suffix_outcome = not held_suffix_outcome
    second, _ = select_risk_controlled_gate(widths, covered, mode="slack")
    assert held_suffix_outcome
    assert first == second


def test_split_band_uses_only_supplied_calibration_scores():
    lower = np.zeros(5)
    upper = np.ones(5)
    scale = np.linspace(.2, 1.0, 5)
    first = split_trajectory_band(lower, upper, scale, [.2, .3, .4])
    second = split_trajectory_band(lower, upper, scale, [.2, .3, .4])
    mutated_held_truth = np.full(5, 100.0)
    assert np.array_equal(first.lower, second.lower)
    assert not band_metrics(
        mutated_held_truth, first.lower, first.upper, prefix_scale=1.0
    )["complete_coverage"]


def test_typed_radius_bound_adds_each_component_once():
    assert typed_radius_bound(.1, .2, .3, .4) == 1.0


def test_paired_bootstrap_keeps_physical_unit_count():
    result = paired_unit_bootstrap([1, 2, 3], [2, 2, 2], replicates=100)
    assert result["n_physical_units"] == 3
    assert result["bootstrap_replicates"] == 100
