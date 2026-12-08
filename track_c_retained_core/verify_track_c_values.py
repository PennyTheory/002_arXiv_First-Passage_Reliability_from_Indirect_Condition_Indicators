"""Verify current Track C manuscript values against shipped workbooks."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from openpyxl import load_workbook

def records(workbook: str, sheet: str) -> list[dict]:
    iterator = load_workbook(TABLES / workbook, read_only=True, data_only=True)[sheet].iter_rows(values_only=True)
    header = next(iterator)
    return [dict(zip(header, row)) for row in iterator]
def one(workbook: str, sheet: str, **criteria) -> dict:
    matches = [row for row in records(workbook, sheet) if
               all(row.get(key) == value for key, value in criteria.items())]
    assert len(matches) == 1, (workbook, sheet, criteria, len(matches))
    return matches[0]
def close(actual, expected) -> None:
    """Compare at the precision printed in the manuscript (decimals of `expected`)."""
    text = repr(float(expected))
    digits = len(text.split(".")[1]) if "." in text and "e" not in text else 6
    digits = min(digits, 6)
    assert round(float(actual), digits) == round(float(expected), digits), (
        f"printed {expected} vs workbook {actual}")

def selected(workbook: str, sheet: str, criteria: dict, fields: tuple[str, ...]) -> dict:
    row = one(workbook, sheet, **criteria)
    return {field: row[field] for field in fields}
def matches(actual, expected) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            matches(actual[key], value) for key, value in expected.items())
    if isinstance(expected, (tuple, list)):
        return type(actual) is type(expected) and len(actual) == len(expected) and all(
            matches(a, e) for a, e in zip(actual, expected))
    if type(expected) in (bool, int):
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, float):
        close(actual, expected)
        return True
    return actual == expected

def main() -> int:
    global TABLES
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "tables",
                        help="Directory containing the Track C Excel workbooks")
    TABLES = parser.parse_args().tables
    checks: list[tuple[str, object, object, dict | None]] = []
    def add(label: str, expected, actual, precision: dict | None = None) -> None:
        checks.append((label, expected, actual, precision))
    t16, t21, t27, t51, t64 = ("T16_phm_causal_validation_selected.xlsx",
        "T21_safe_mechanism_selector.xlsx", "T27_post_unlock_mechanism_selector.xlsx",
        "T51_end_to_end_joint_recovery.xlsx", "T64_cross_domain_crossfit_utility.xlsx")
    add("T16_phm_r2_at_20_percent", {"DRIFT": 0.792, "PCHIP": 0.791},
        {"DRIFT": selected(t16, "summary", {"prefix_fraction": 0.2,
         "method": "DRIFT-validation-selected"}, ("R2_mean",))["R2_mean"],
         "PCHIP": selected(t16, "summary", {"prefix_fraction": 0.2,
         "method": "PCHIP extrapolation"}, ("R2_mean",))["R2_mean"]})
    prefix_rows = {(r["prefix_fraction"], r["method"]): r["R2_mean"]
                   for r in records(t16, "summary")}
    add("T16_phm_prefix_comparisons",
        {"DRIFT_at_5_and_10_beats_linear": True,
         "DRIFT_at_40_loses_to_linear": True},
        {"DRIFT_at_5_and_10_beats_linear": all(
             prefix_rows[(p, "DRIFT-validation-selected")] >
             prefix_rows[(p, "Linear-time extrapolation")] for p in (0.05, 0.10)),
         "DRIFT_at_40_loses_to_linear": prefix_rows[(0.40,
             "DRIFT-validation-selected")] < prefix_rows[(0.40,
             "Linear-time extrapolation")]})
    add("T21_femto_mean_r2_and_normalized_rmse",
        {"R2_mean": 0.282, "normalized_RMSE_mean": 0.191},
        selected(t21, "summary", {"family": "FEMTO-v3",
                 "regime": "not_applicable", "method": "Selective mechanism transport"},
                ("R2_mean", "normalized_RMSE_mean")))
    add("T27_xjtu_mean_r2_and_normalized_rmse",
        {"R2_mean": -0.415, "normalized_RMSE_mean": 0.347},
        selected(t27, "summary", {"family": "XJTU-frozen",
                 "regime": "not_applicable", "method": "Selective mechanism transport"},
                ("R2_mean", "normalized_RMSE_mean")))
    for target, global_width, local_width, local_coverage in (
        ("B1_3", 2.06, 0.461, 1), ("B2_3", 9.09, 1.083, 1),
        ("B3_3", 1.55, 0.193, 0),
    ):
        global_row = one("T22_femto_v3_trajectory_conformal.xlsx", "target_metrics",
                         target=target, method="Trajectory-max conformal (8 trajectories)")
        local_row = one("T22_femto_v3_trajectory_conformal.xlsx", "target_metrics",
                        target=target, method="Local-information kNN-max (descriptive)")
        add(f"T22_femto_width_and_coverage_{target}",
            {"global_width": global_width, "global_coverage": 1,
             "local_width": local_width, "local_coverage": local_coverage},
            {"global_width": global_row["normalized_width"],
             "global_coverage": global_row["path_coverage"],
             "local_width": local_row["normalized_width"],
             "local_coverage": local_row["path_coverage"]},
            {"global_width": 2, "local_width": 3})
    for regime, mean, sd in (("interpolation", 0.991, 0.012),
                             ("extrapolation", 0.964, 0.029)):
        add(f"T21_reaction_diffusion_{regime}", {"R2_mean": mean, "R2_sd": sd},
            selected(t21, "summary", {"family": "Reaction-diffusion-parameter",
                     "regime": regime, "method": "Selective mechanism transport"},
                    ("R2_mean", "R2_sd")))
    for config, values in (
        ("connected__anchored__quadratic", (0.134, 0.228, 0.764)),
        ("connected__anchored__affine", (0.114, 0.113, 0.764)),
        ("connected__distributed_bridge_anchor__quadratic_fixed",
         (0.0716, 0.111, 0.768)),
    ):
        fields = ("mean_observation_suffix_RMSE", "mean_latent_RMSE_after_legal_alignment",
                  "mean_increment_correlation")
        add(f"T51_table5_{config}", dict(zip(fields, values)),
            selected(t51, "factor_summary", {"configuration": config}, fields))
    for method, values in (("Nonlinear state-space VAE", (0.0766, 0.0261, 0.739)),
                           ("GP state-space surrogate", (0.309, 0.117, 0.000))):
        fields = ("mean_observation_suffix_RMSE", "mean_latent_RMSE",
                  "mean_increment_correlation")
        add(f"T51_table5_{method}", dict(zip(fields, values)),
            selected(t51, "baseline_summary", {"method": method}, fields))
    add("T29_hairlab_r2_and_wins", {"R2_mean": 0.609, "wins": 12, "cells": 15},
        {"R2_mean": selected("T29_locked_battery_external.xlsx", "physical_cell_summary",
         {"family": "HAIRLAB-locked", "method": "Locked safe mechanism transport"},
         ("R2_mean",))["R2_mean"],
         **_paired("HAIRLAB-locked")})
    add("T29_mit_r2_and_wins", {"R2_mean": -0.180, "wins": 16, "cells": 20},
        {"R2_mean": selected("T29_locked_battery_external.xlsx", "physical_cell_summary",
         {"family": "MIT-Severson-locked", "method": "Locked safe mechanism transport"},
         ("R2_mean",))["R2_mean"],
         **_paired("MIT-Severson-locked")})
    add("T38_nasa_pcoe_r2", {"fusion_equal_cell_mean_R2": -242.607},
        selected("T38_nasa_pcoe_confirmatory.xlsx", "confirmatory_decision", {},
                 ("fusion_equal_cell_mean_R2",)))
    support = records("T40_nasa_pcoe_postunlock_shape.xlsx", "support_summary")
    add("T40_nasa_pcoe_28_target_support_alarm",
        [{"n_targets": 28, "n_accepted": 0}] * len(support),
        [{"n_targets": r["n_targets"], "n_accepted": r["n_accepted"]}
         for r in support])
    add("T44_nasa_classic_mean_r2", {"mean_R2": -6.495},
        selected("T44_cet_drift_nasa_classic_locked.xlsx", "confirmatory_decision", {},
                 ("mean_R2",)))
    for protocol, rmse, pooled, wins in (
        ("LOGO-unseen-protocol", 0.3196, 0.0185, 23),
        ("peer-CV-same-protocol", 0.3110, 0.0625, 24),
    ):
        equal = selected("T48_bridge_drift_postunlock_crossfit.xlsx", "equal_cell_summary",
                         {"protocol": protocol, "method": "Bridge-DRIFT"},
                         ("mean_RMSE_Ah",))
        pooled_row = selected("T48_bridge_drift_postunlock_crossfit.xlsx", "pooled_summary",
                              {"protocol": protocol, "method": "Bridge-DRIFT"},
                              ("pooled_R2",))
        paired = _paired_protocol(protocol)
        add(f"T48_battery_bridge_{protocol}",
            {"mean_RMSE_Ah": rmse, "pooled_R2": pooled, "RMSE_wins": wins,
             "n_cells": 34},
            {**equal, **pooled_row, **paired})
    peer_support = [r for r in records("T48_bridge_drift_postunlock_crossfit.xlsx", "support_decisions")
                    if r["protocol"] == "peer-CV-same-protocol"]
    add("T48_peer_reference_graph_acceptance", {"accepted_targets": 1},
        {"accepted_targets": sum(bool(r["reference_state_accepted"])
                                  for r in peer_support)})
    policies = (
        ("Always POINT", (0.037, 0.963, 1.000, 1.296)),
        ("Ensemble variance", (0.278, 0.867, 0.278, 0.478)),
        ("Mahalanobis OOD", (0.037, 0.963, 1.000, 1.296)),
        ("Conformal only", (0.630, 0.000, 1.000, 0.341)),
        ("Identification certificate", (0.963, 0.000, 0.000, 0.0074)),
    )
    fields = ("route_accuracy", "invalid_point_rate", "unsafe_acceptance_rate", "decision_regret")
    for policy, values in policies:
        add(f"T54_table6_{policy}", dict(zip(fields, values)),
            selected("T54_router_baseline_comparison.xlsx", "policy_summary",
                     {"policy": policy, "n_requests": 162}, fields))
    request_rows = records("T55_estimand_aware_controlled.xlsx", "request_summary")
    add("T55_48_requests_and_75_percent_nonpoint",
        {"requests": 48, "nonpoint": 36, "all_routes_correct": True},
        {"requests": sum(r["n_requests"] for r in request_rows),
         "nonpoint": sum(r["n_requests"] for r in request_rows
                         if r["certificate_mode"] != "POINT"),
         "all_routes_correct": all(r["route_accuracy"] == 1 for r in request_rows)})
    add("T64_battery_frozen_identification_21_of_34",
        {"n_physical_units": 34, "point_acceptance": 21 / 34, "selective_risk": 0.172},
        selected(t64, "domain_summary", {"domain": "Batteries",
                 "policy": "Frozen identification"},
                ("n_physical_units", "point_acceptance", "selective_risk")))
    add("T64_battery_slack_risk_refuses_all", {"point_acceptance": 0},
        selected(t64, "domain_summary", {"domain": "Batteries",
                 "policy": "Cross-fit slack risk"}, ("point_acceptance",)))
    for policy, risk in (("Cross-fit matched prefix", 0.329), ("Always POINT", 0.594)):
        add(f"T64_battery_{policy}_selective_risk", {"selective_risk": risk},
            selected(t64, "domain_summary", {"domain": "Batteries", "policy": policy},
                     ("selective_risk",)))
    add("T64_slack_risk_accepts_one_catastrophic_bearing",
        {"n_physical_units": 6, "point_acceptance": 1 / 6,
         "catastrophic_point_rate": 1},
        selected(t64, "domain_summary", {"domain": "Bearings",
                 "policy": "Cross-fit slack risk"},
                ("n_physical_units", "point_acceptance", "catastrophic_point_rate")))
    add("T64_reaction_diffusion_all_six_at_rmse_0.074",
        {"n_physical_units": 6, "point_acceptance": 1, "selective_risk": 0.074},
        selected(t64, "domain_summary", {"domain": "Reaction--diffusion",
                 "policy": "Frozen identification"},
                ("n_physical_units", "point_acceptance", "selective_risk")))
    add("T64_single_tool_target_no_point_acceptance",
        {"n_physical_units": 1, "point_acceptance": 0},
        selected(t64, "domain_summary", {"domain": "Tool wear",
                 "policy": "Frozen identification"},
                ("n_physical_units", "point_acceptance")))
    add("T64_47_cross_domain_units", {"physical_units": 47},
        {"physical_units": records(t64, "provenance")[0]["physical_units"]})
    for method, coverage, width in (
        ("projection + protocol-local conformal", 0.500, 0.701),
        ("bounded scenario union + max residual", 2 / 3, 1.443),
        ("naive parameter-box + pooled conformal", 1.000, 1.823),
    ):
        add(f"T57_projection_coverage_width_{method}",
            {"complete_suffix_coverage": coverage, "median_normalized_width": width},
            selected("T57_estimand_projected_sets.xlsx", "method_summary",
                     {"method": method},
                     ("complete_suffix_coverage", "median_normalized_width")))
    add("T59_target_blind_repair_coverage_width_and_interval",
        {"complete_suffix_coverage": 1, "median_normalized_width": 1.083,
         "complete_coverage_exact_CI_low": 0.541,
         "complete_coverage_exact_CI_high": 1},
        selected("T59_prefix_adaptive_cvplus.xlsx", "target_summary",
                 {"method": "prefix-adaptive knee-scenario CV+"},
                 ("complete_suffix_coverage", "median_normalized_width",
                  "complete_coverage_exact_CI_low", "complete_coverage_exact_CI_high")))
    policy_rows = {r["policy"]: r for r in records(
        "T61_post_selection_route_validity.xlsx", "policy_summary")}
    add("T61_role_separated_coverage_counts",
        {"always_SET": 15, "slack_n_SET": 9, "slack_covered": 8, "strict_n_SET": 0},
        {"always_SET": policy_rows["always SET"]["complete_coverage_count"],
         "slack_n_SET": policy_rows["slack finite-class"]["n_SET"],
         "slack_covered": policy_rows["slack finite-class"]["complete_coverage_count"],
         "strict_n_SET": policy_rows["strict RCPS"]["n_SET"]})
    consensus = records("T61_post_selection_route_validity.xlsx", "target_consensus")
    add("T61_consensus_refuses_all_six_at_four_of_five",
        {"targets": 6, "all_refuse": True, "all_use_four_of_five": True},
        {"targets": len(consensus),
         "all_refuse": all(r["route_before_suffix"] == "REFUSE" for r in consensus),
         "all_use_four_of_five": all(r["consensus_rule"].startswith(
             "SET iff at least 4/5") for r in consensus)})
    gates = [r for r in records("T61_post_selection_route_validity.xlsx",
                                "gate_certificates")
             if r["mode"] == "slack" and r["accepted_units"] > 0]
    add("T61_slack_gate_epsilon_and_coverage_bounds",
        {"epsilon": (0.670, 0.821), "coverage_lower": (0.079, 0.230)},
        {"epsilon": (min(r["epsilon"] for r in gates),
                     max(r["epsilon"] for r in gates)),
         "coverage_lower": (min(r["certified_coverage_lower"] for r in gates),
                            max(r["certified_coverage_lower"] for r in gates))})
    ablations = [r for r in records("T62_adaptive_mechanism_ablation.xlsx",
                                    "configuration_summary")
                 if r["route_factor"] == "always_set"]
    by_config = {r["configuration"]: r for r in ablations}
    add("T62_ablation_coverage_counts_and_widths",
        {"coverage": {"reference_full": 15 / 19, "remove_bias": 16 / 19,
                       "remove_knee": 12 / 19},
         "width": {"reference_full": 0.976, "remove_bias": 0.884}},
        {"coverage": {name: by_config[name]["accepted_complete_coverage"]
                      for name in ("reference_full", "remove_bias", "remove_knee")},
         "width": {name: by_config[name]["median_suffix_normalized_width_SET"]
                   for name in ("reference_full", "remove_bias")}})
    stability = records("T63_small_sample_stability.xlsx", "threshold_stability")
    loo = records("T63_small_sample_stability.xlsx", "target_LOO_calibration")
    add("T63_stability_gate_and_leave_one_out_counts",
        {"repeats": 100, "no_threshold": 52, "loo_checks": 114},
        {"repeats": len(stability),
         "no_threshold": sum(r["slack_threshold"] is None for r in stability),
         "loo_checks": len(loo)})
    for policy, risk in (("Frozen identification", 0.158),
                         ("Cross-fit matched prefix", 0.222),
                         ("Cross-fit slack risk", 0.243)):
        add(f"T64_macro_selective_risk_{policy}", {"macro_selective_risk": risk},
            selected(t64, "macro_domain_summary", {"policy": policy},
                     ("macro_selective_risk",)))
    passed = 0
    for label, expected, actual, precision in checks:
        compared = dict(actual) if precision else actual
        if precision:
            for field, digits in precision.items():
                compared[field] = round(actual[field], digits)
        try:
            ok = matches(compared, expected)
        except (AssertionError, TypeError, ValueError):
            ok = False
        passed += int(ok)
        print(f"{'PASS' if ok else 'FAIL'} {label} expected={expected} actual={actual}")
    print(f"{passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1
def _paired(family: str) -> dict:
    row = one("T29_locked_battery_external.xlsx", "paired_cell_tests", family=family, baseline="Recent positive-rate extrapolation")
    return {"wins": row["wins"], "cells": row["n_independent_target_cells"]}
def _paired_protocol(protocol: str) -> dict:
    row = one("T48_bridge_drift_postunlock_crossfit.xlsx", "paired_tests", protocol=protocol, primary="Bridge-DRIFT", comparator="Transition-only ablation")
    return {"RMSE_wins": row["RMSE_wins"], "n_cells": row["n_cells"]}
if __name__ == "__main__":
    raise SystemExit(main())
