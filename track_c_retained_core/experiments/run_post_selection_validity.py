"""Post-selection validity, ablation, stability, and cross-domain utility.

T61--T64 and F48--F51 are new post-unlock audits.  The script never overwrites
T44--T60/F38--F47.  Controlled target suffixes are read only after target bands,
gate certificates, and routes are frozen.
"""
from __future__ import annotations

import os
import pickle
import sys
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from drift.joint_observation_state import build_observation_cohort
from drift.adaptive_trajectory_calibration import (
    adapt_prefix_dynamics, learn_rate_prior, select_width_threshold,
    strict_cvplus_band, trajectory_nonconformity,
)
from drift.joint_observation_state import fit_joint_state_bridge, hide_future_controls
from drift.post_selection_validity import (
    band_metrics, exact_binomial_interval, five_fold_role_rotations,
    paired_unit_bootstrap, select_risk_controlled_gate, split_trajectory_band,
)
from experiments.run_adaptive_trajectory_calibration import (
    ADAPTATION_SPECS, ENGINE_SPECS, _inner_validation, _prefix_length,
    _role_cohort, _validation_loss,
)


T61 = os.path.join(C.TAB_DIR, "T61_post_selection_route_validity.xlsx")
T62 = os.path.join(C.TAB_DIR, "T62_adaptive_mechanism_ablation.xlsx")
T63 = os.path.join(C.TAB_DIR, "T63_small_sample_stability.xlsx")
T64 = os.path.join(C.TAB_DIR, "T64_cross_domain_crossfit_utility.xlsx")
F48 = os.path.join(C.FIG_DIR, "F48_post_selection_coverage.png")
F49 = os.path.join(C.FIG_DIR, "F49_mechanism_ablation.png")
F50 = os.path.join(C.FIG_DIR, "F50_small_sample_stability.png")
F51 = os.path.join(C.FIG_DIR, "F51_cross_domain_utility.png")

CACHE_DIR = Path(C.CACHE_DIR) / "adaptive_cvplus_nested"
ABLATION_CACHE_DIR = Path(C.CACHE_DIR) / "post_selection_ablation_bank"
ALPHA = 0.10
DELTA = 0.10
SEED = 20260730
REFUSAL_COSTS = (0.10, 0.25, 0.50, 1.00)


def load_t59_cache():
    folds = []
    for fold in range(5):
        path = CACHE_DIR / f"fold_{fold}_v2.pkl"
        with path.open("rb") as handle:
            value = pickle.load(handle)
        if value.get("version") != 2 or value.get("fold") != fold:
            raise RuntimeError(f"invalid T59 fold cache: {path}")
        folds.append(value)
    held = [row for fold in folds for row in fold["held_results"]]
    if len(held) != 19 or len({row["name"] for row in held}) != 19:
        raise RuntimeError("T59 cache must contain 19 unique held physical units")
    return folds, held


def _adapted_member_path(member, unit, controls, device):
    return adapt_prefix_dynamics(
        member["fit"].model, unit, prefix_length=_prefix_length(unit),
        prior=member["prior"], mode=member["mode"],
        prior_strength=member["strength"], controls=controls, device=device,
    ).observation


def _member_path_bundle(members, unit, knee_times, device):
    prefix = _prefix_length(unit)
    hidden = hide_future_controls(unit, prefix)
    base = np.stack([
        _adapted_member_path(member, unit, hidden, device) for member in members])
    scenarios = []
    for member in members:
        for knee_time in knee_times:
            controls = hidden.copy()
            if knee_time is not None:
                controls[max(prefix, int(knee_time) - 3):, -1] = 1.0
            scenarios.append(_adapted_member_path(member, unit, controls, device))
    scenarios = np.stack(scenarios)
    return {
        "center": np.mean(base, axis=0),
        "lower": np.min(base, axis=0), "upper": np.max(base, axis=0),
        "scenario_lower": np.min(scenarios, axis=0),
        "scenario_upper": np.max(scenarios, axis=0),
        "members": len(members),
        "member_labels": ";".join(member["label"] for member in members),
        "modes": ";".join(member["mode"] for member in members),
    }


def _fit_ablation_fold(base, fold_output, fold, device):
    units = {unit.name: unit for unit in base.units}
    development = list(fold_output["outer_development"])
    n_validation = max(2, min(3, len(development) // 5))
    tag = f"outer{fold}_final"
    stable_offset = sum((index + 1) * ord(character)
                        for index, character in enumerate(tag))
    validation_names = _inner_validation(
        development, n_validation, stable_offset % len(development))
    train_names = [name for name in development if name not in validation_names]
    fit_cohort = _role_cohort(base, train_names, validation_names)
    engine_members, audit_rows = [], []
    for spec in ENGINE_SPECS:
        fit = fit_joint_state_bridge(
            fit_cohort, quadratic_bridge=spec["quadratic"],
            anchored_scale=False, robust_likelihood=spec["robust"],
            epochs=700, learning_rate=0.012, patience=12,
            validation_every=25, seed=spec["seed"], device=device)
        priors = {
            mode: learn_rate_prior(
                fit.model, [units[name] for name in train_names], mode=mode,
                device=device)
            for mode in {value[0] for value in ADAPTATION_SPECS}
        }
        for mode in ("none", "scale", "scale_warp"):
            settings = [value for value in ADAPTATION_SPECS if value[0] == mode]
            evaluated = []
            for _, strength in settings:
                loss = _validation_loss(
                    fit.model, priors[mode], mode, strength,
                    [units[name] for name in validation_names], device)
                evaluated.append((loss, strength))
                audit_rows.append({
                    "fold": fold, "engine": spec["label"], "mode": mode,
                    "prior_strength": strength, "validation_RMSE": loss,
                    "train_units": ";".join(train_names),
                    "validation_units": ";".join(validation_names),
                    "target_suffix_used": False,
                })
            loss, strength = min(evaluated)
            engine_members.append({
                "fit": fit, "prior": priors[mode], "mode": mode,
                "strength": strength, "loss": loss, "label": spec["label"],
            })

    best_by_engine = []
    for spec in ENGINE_SPECS:
        candidates = [value for value in engine_members
                      if value["label"] == spec["label"]]
        best_by_engine.append(min(candidates, key=lambda value: value["loss"]))

    held_names = list(fold_output["held_names"])
    target_names = sorted(fold_output["target_results"])
    output = {"version": 1, "fold": fold, "audit_rows": audit_rows,
              "held": {}, "target": {}}
    knee_default = (None, 55, 65, 75)
    knee_grids = {
        "early_50_60_70": (None, 50, 60, 70),
        "default_55_65_75": knee_default,
        "late_60_70_80": (None, 60, 70, 80),
    }
    for name in held_names + target_names:
        unit = units[name]
        stored = {"variants": {}, "tolerances": {}, "knee_grids": {}}
        for dynamics in ("none", "scale", "scale_warp"):
            candidates = [value for value in engine_members if value["mode"] == dynamics]
            best = min(candidates, key=lambda value: value["loss"])
            rashomon = [value for value in candidates
                        if value["loss"] <= best["loss"] * 1.10]
            stored["variants"][f"{dynamics}|single_validation_best"] = (
                _member_path_bundle([best], unit, knee_default, device))
            stored["variants"][f"{dynamics}|coherent_rashomon"] = (
                _member_path_bundle(rashomon, unit, knee_default, device))
        selected_best = min(best_by_engine, key=lambda value: value["loss"])
        for tolerance in (.05, .10, .15, .20):
            retained = [value for value in best_by_engine
                        if value["loss"] <= selected_best["loss"] * (1 + tolerance)]
            stored["tolerances"][f"{tolerance:.2f}"] = _member_path_bundle(
                retained, unit, knee_default, device)
        full_members = [value for value in best_by_engine
                        if value["loss"] <= selected_best["loss"] * 1.10]
        stored["variants"]["validation_selected|single_validation_best"] = (
            _member_path_bundle([selected_best], unit, knee_default, device))
        stored["variants"]["validation_selected|coherent_rashomon"] = (
            _member_path_bundle(full_members, unit, knee_default, device))
        for label, grid in knee_grids.items():
            stored["knee_grids"][label] = _member_path_bundle(
                full_members, unit, grid, device)
        destination = "held" if name in held_names else "target"
        output[destination][name] = stored
    return output


def load_or_fit_ablation_bank(folds, device):
    ABLATION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    base = build_observation_cohort(connected=True, seed=20260723)
    outputs = []
    for fold, fold_output in enumerate(folds):
        path = ABLATION_CACHE_DIR / f"fold_{fold}_v1.pkl"
        if path.exists():
            with path.open("rb") as handle:
                output = pickle.load(handle)
            if output.get("version") == 1 and output.get("fold") == fold:
                print("loaded", path)
                outputs.append(output)
                continue
        print("fitting ablation engine bank fold", fold)
        output = _fit_ablation_fold(base, fold_output, fold, device)
        with path.open("wb") as handle:
            pickle.dump(output, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print("saved", path)
        outputs.append(output)
    return outputs


def _row_path(row, *, scenario=True, bias=True, shape="learned"):
    start = int(row["suffix_start"])
    low_key = "scenario_lower" if scenario else "lower"
    high_key = "scenario_upper" if scenario else "upper"
    low = np.asarray(row[low_key][start:], float).copy()
    high = np.asarray(row[high_key][start:], float).copy()
    learned_bias = np.asarray(row["bias"], float)
    if bias is True or bias == "quadratic_horizon":
        correction = learned_bias
    elif bias == "constant":
        correction = np.full_like(learned_bias, learned_bias[0])
    else:
        correction = np.zeros_like(learned_bias)
    learned_scale = np.asarray(row["scale"], float)
    if shape == "learned" or shape == "learned_shape":
        scale = learned_scale
    elif shape == "linear_horizon":
        scale = np.linspace(learned_scale[0], learned_scale[-1], len(learned_scale))
    elif shape == "constant":
        scale = np.full_like(learned_scale, np.mean(learned_scale))
    else:
        raise ValueError(shape)
    return low + correction, high + correction, np.maximum(scale, 1e-6)


def _metrics_with_radius(row, calibration_scores):
    low, high, scale = _row_path(row)
    band = split_trajectory_band(low, high, scale, calibration_scores, alpha=ALPHA)
    start = int(row["suffix_start"])
    truth = np.asarray(row["truth"][start:], float)
    suffix_span = max(float(np.ptp(truth)), 0.05)
    metrics = band_metrics(
        truth, band.lower, band.upper, prefix_scale=row["prefix_scale"],
        suffix_normalizer=suffix_span)
    return metrics, band


def _gate_pool_metrics(held, calibration_folds, gate_folds):
    calibration = [row for row in held if row["fold"] in calibration_folds]
    gate = [row for row in held if row["fold"] in gate_folds]
    scores = [row["scenario_score"] for row in calibration]
    rows = []
    for row in gate:
        metrics, band = _metrics_with_radius(row, scores)
        rows.append({
            "unit": row["name"], "outer_fold": row["fold"], **metrics,
            "radius": band.radius, "calibration_units": band.calibration_units,
        })
    return rows


def post_selection_oof(folds, held):
    decisions, certificates, frontier_rows, role_rows = [], [], [], []
    for roles in five_fold_role_rotations():
        calibration = [row for row in held
                       if row["fold"] in roles.set_calibration_folds]
        evaluation = [row for row in held if row["fold"] == roles.held_fold]
        gate_rows = _gate_pool_metrics(
            held, roles.set_calibration_folds, roles.gate_selection_folds)
        gate_widths = [row["prefix_normalized_width"] for row in gate_rows]
        gate_covered = [row["complete_coverage"] for row in gate_rows]
        strict, strict_frontier = select_risk_controlled_gate(
            gate_widths, gate_covered, mode="strict", alpha=ALPHA, delta=DELTA)
        slack, slack_frontier = select_risk_controlled_gate(
            gate_widths, gate_covered, mode="slack", alpha=ALPHA, delta=DELTA)
        for certificate in (strict, slack):
            certificates.append({
                "held_fold": roles.held_fold,
                "set_calibration_folds": ";".join(map(str, roles.set_calibration_folds)),
                "gate_selection_folds": ";".join(map(str, roles.gate_selection_folds)),
                **certificate.__dict__,
            })
        for mode, values in (("strict", strict_frontier), ("slack", slack_frontier)):
            for value in values:
                frontier_rows.append({"held_fold": roles.held_fold, "mode": mode, **value})
        role_rows.append({
            "held_fold": roles.held_fold,
            "evaluation_units": ";".join(row["name"] for row in evaluation),
            "set_calibration_units": ";".join(row["name"] for row in calibration),
            "gate_selection_units": ";".join(row["unit"] for row in gate_rows),
            "roles_disjoint": True,
            "evaluation_suffix_used_for_set_or_gate": False,
        })
        calibration_scores = [row["scenario_score"] for row in calibration]
        for row in evaluation:
            metrics, band = _metrics_with_radius(row, calibration_scores)
            policies = {
                "always SET": True,
                "strict RCPS": strict.threshold is not None
                    and metrics["prefix_normalized_width"] <= strict.threshold,
                "slack finite-class": slack.threshold is not None
                    and metrics["prefix_normalized_width"] <= slack.threshold,
            }
            for policy, accepted in policies.items():
                decisions.append({
                    "unit": row["name"], "outer_fold": row["fold"],
                    "policy": policy, "route": "SET" if accepted else "REFUSE",
                    **metrics, "set_radius": band.radius,
                    "set_calibration_units": band.calibration_units,
                    "gate_threshold": (np.inf if policy == "always SET" else
                                       (strict.threshold if policy == "strict RCPS"
                                        else slack.threshold)),
                    "held_suffix_used_for_set_or_gate": False,
                })
    return (pd.DataFrame(role_rows), pd.DataFrame(certificates),
            pd.DataFrame(frontier_rows), pd.DataFrame(decisions))


def _summarize_route_decisions(decisions):
    rows = []
    for policy, group in decisions.groupby("policy"):
        accepted = group[group.route == "SET"]
        successes = int(accepted.complete_coverage.sum())
        low, high = exact_binomial_interval(successes, len(accepted))
        rows.append({
            "policy": policy, "n_physical_units": len(group),
            "n_SET": len(accepted), "acceptance": len(accepted) / len(group),
            "complete_coverage_count": successes,
            "accepted_complete_coverage": (successes / len(accepted)
                                             if len(accepted) else np.nan),
            "accepted_coverage_exact_CI_low": low,
            "accepted_coverage_exact_CI_high": high,
            "unconditional_covered_and_SET": float(
                (group.complete_coverage & (group.route == "SET")).mean()),
            "median_prefix_normalized_width_SET": (
                float(accepted.prefix_normalized_width.median())
                if len(accepted) else np.nan),
            "median_suffix_normalized_width_SET": (
                float(accepted.suffix_normalized_width.median())
                if len(accepted) else np.nan),
        })
    return pd.DataFrame(rows)


def target_post_selection(folds, held):
    target_names = sorted(folds[0]["target_results"])
    branch_rows, frozen = [], {target: [] for target in target_names}
    for roles in five_fold_role_rotations():
        calibration = [row for row in held
                       if row["fold"] in roles.set_calibration_folds]
        gate_rows = _gate_pool_metrics(
            held, roles.set_calibration_folds, roles.gate_selection_folds)
        slack, _ = select_risk_controlled_gate(
            [row["prefix_normalized_width"] for row in gate_rows],
            [row["complete_coverage"] for row in gate_rows],
            mode="slack", alpha=ALPHA, delta=DELTA)
        strict, _ = select_risk_controlled_gate(
            [row["prefix_normalized_width"] for row in gate_rows],
            [row["complete_coverage"] for row in gate_rows],
            mode="strict", alpha=ALPHA, delta=DELTA)
        scores = [row["scenario_score"] for row in calibration]
        for target in target_names:
            row = folds[roles.held_fold]["target_results"][target]
            low, high, scale = _row_path(row)
            band = split_trajectory_band(low, high, scale, scores, alpha=ALPHA)
            width = float(np.mean(band.upper - band.lower))
            normalized = width / row["prefix_scale"]
            accepted = slack.threshold is not None and normalized <= slack.threshold
            branch_rows.append({
                "target": target, "branch": roles.held_fold,
                "set_calibration_folds": ";".join(map(str, roles.set_calibration_folds)),
                "gate_selection_folds": ";".join(map(str, roles.gate_selection_folds)),
                "slack_threshold": slack.threshold,
                "strict_threshold": strict.threshold,
                "prefix_normalized_width": normalized,
                "slack_route_before_suffix": "SET" if accepted else "REFUSE",
                "target_suffix_used": False,
            })
            frozen[target].append({
                "accepted": accepted, "lower": band.lower, "upper": band.upper,
                "width": width, "prefix_width": normalized,
            })

    # This is the first target-suffix read in this function.
    cohort = build_observation_cohort(connected=True, seed=20260723)
    unit_map = {unit.name: unit for unit in cohort.units}
    consensus_rows = []
    for target, branches in frozen.items():
        accepted = [branch for branch in branches if branch["accepted"]]
        consensus = len(accepted) >= 4
        unit = unit_map[target]
        start = int(round(.20 * len(unit.observations)))
        truth = np.asarray(unit.observations[start:], float)
        for branch_index, branch in enumerate(branches):
            branch_covered = ((truth >= branch["lower"])
                              & (truth <= branch["upper"]))
            matching = next(row for row in branch_rows
                            if row["target"] == target
                            and row["branch"] == branch_index)
            matching["complete_coverage_scoring_only"] = bool(
                np.all(branch_covered))
            matching["point_coverage_scoring_only"] = float(
                np.mean(branch_covered))
        if consensus:
            lower = np.min(np.stack([value["lower"] for value in accepted]), axis=0)
            upper = np.max(np.stack([value["upper"] for value in accepted]), axis=0)
            metrics = band_metrics(
                truth, lower, upper,
                prefix_scale=max(float(abs(np.median(unit.observations[:start]))), .10),
                suffix_normalizer=max(float(np.ptp(truth)), .05))
        else:
            metrics = {key: np.nan for key in (
                "complete_coverage", "point_coverage", "mean_width",
                "prefix_normalized_width", "suffix_normalized_width")}
        consensus_rows.append({
            "target": target, "accepted_branches": len(accepted),
            "consensus_rule": "SET iff at least 4/5 branches accept; union accepted bands",
            "route_before_suffix": "SET" if consensus else "REFUSE",
            **metrics, "target_suffix_used_for_route": False,
            "target_suffix_used_for_scoring_only": True,
        })
    return pd.DataFrame(branch_rows), pd.DataFrame(consensus_rows)


def write_t61(folds, held):
    roles, certificates, frontiers, decisions = post_selection_oof(folds, held)
    summary = _summarize_route_decisions(decisions)
    target_branches, target_consensus = target_post_selection(folds, held)
    provenance = pd.DataFrame([{
        "status": "post-unlock honest role-separated post-selection audit",
        "physical_development_units": 19, "controlled_target_units": 6,
        "alpha": ALPHA, "delta": DELTA, "fixed_gate_candidates": 22,
        "role_rotation": "1 held fold; 2 set-calibration folds; 2 gate folds",
        "target_suffix_used_for_fit_set_gate_or_route": False,
        "target_suffix_used_for_scoring_only": True,
        "target_branches_counted_as_independent_units": False,
        "target_diagnostic_radius_0.385_used": False,
        "time_points_counted_as_units": False,
    }])
    with pd.ExcelWriter(T61) as writer:
        roles.to_excel(writer, sheet_name="role_audit", index=False)
        certificates.to_excel(writer, sheet_name="gate_certificates", index=False)
        frontiers.to_excel(writer, sheet_name="gate_frontiers", index=False)
        decisions.to_excel(writer, sheet_name="honest_OOF_decisions", index=False)
        summary.to_excel(writer, sheet_name="policy_summary", index=False)
        target_branches.to_excel(writer, sheet_name="target_branches", index=False)
        target_consensus.to_excel(writer, sheet_name="target_consensus", index=False)
        provenance.to_excel(writer, sheet_name="provenance", index=False)
    return certificates, decisions, summary, target_consensus


def _variant_path(row, stored, *, dynamics, model_set, bias, shape, knee):
    prediction = stored["variants"][f"{dynamics}|{model_set}"]
    start = int(row["suffix_start"])
    if knee == "fixed_union_55_65_75":
        low = np.asarray(prediction["scenario_lower"][start:], float)
        high = np.asarray(prediction["scenario_upper"][start:], float)
    else:
        low = np.asarray(prediction["lower"][start:], float)
        high = np.asarray(prediction["upper"][start:], float)
    learned_bias = np.asarray(row["bias"], float)
    if bias == "quadratic_horizon":
        correction = learned_bias
    elif bias == "constant":
        correction = np.full_like(learned_bias, learned_bias[0])
    elif bias == "none":
        correction = np.zeros_like(learned_bias)
    else:
        raise ValueError(bias)
    learned_scale = np.asarray(row["scale"], float)
    if shape == "learned_shape":
        scale = learned_scale
    elif shape == "linear_horizon":
        scale = np.linspace(learned_scale[0], learned_scale[-1], len(learned_scale))
    elif shape == "constant":
        scale = np.full_like(learned_scale, np.mean(learned_scale))
    else:
        raise ValueError(shape)
    return low + correction, high + correction, np.maximum(scale, 1e-6)


def _configuration_records(config, folds, held, bank):
    records = []
    by_name = {row["name"]: row for row in held}
    for name, row in by_name.items():
        stored = bank[row["fold"]]["held"][name]
        low, high, scale = _variant_path(row, stored, **config)
        start = int(row["suffix_start"])
        truth = np.asarray(row["truth"][start:], float)
        score = trajectory_nonconformity(truth, low, high, scale)
        records.append({
            "name": name, "fold": row["fold"], "truth": truth,
            "low": low, "high": high, "scale": scale, "score": score,
            "prefix_scale": row["prefix_scale"],
            "suffix_scale": max(float(np.ptp(truth)), .05),
        })
    return records


def _honest_config_decisions(config_id, config, records):
    rows = []
    for roles in five_fold_role_rotations():
        calibration = [row for row in records
                       if row["fold"] in roles.set_calibration_folds]
        gate = [row for row in records if row["fold"] in roles.gate_selection_folds]
        evaluation = [row for row in records if row["fold"] == roles.held_fold]
        scores = [row["score"] for row in calibration]
        gate_metrics = []
        for row in gate:
            band = split_trajectory_band(
                row["low"], row["high"], row["scale"], scores, alpha=ALPHA)
            gate_metrics.append({
                **band_metrics(
                    row["truth"], band.lower, band.upper,
                    prefix_scale=row["prefix_scale"],
                    suffix_normalizer=row["suffix_scale"]),
            })
        width_threshold, _ = select_width_threshold(
            [row["prefix_normalized_width"] for row in gate_metrics],
            [row["complete_coverage"] for row in gate_metrics],
            minimum_coverage=.90, minimum_acceptance=.50)
        risk_gate, _ = select_risk_controlled_gate(
            [row["prefix_normalized_width"] for row in gate_metrics],
            [row["complete_coverage"] for row in gate_metrics],
            mode="slack", alpha=ALPHA, delta=DELTA)
        for row in evaluation:
            band = split_trajectory_band(
                row["low"], row["high"], row["scale"], scores, alpha=ALPHA)
            metrics = band_metrics(
                row["truth"], band.lower, band.upper,
                prefix_scale=row["prefix_scale"],
                suffix_normalizer=row["suffix_scale"])
            routes = {
                "always_set": True,
                "width_gate": width_threshold is not None
                    and metrics["prefix_normalized_width"] <= width_threshold,
                "risk_control_gate": risk_gate.threshold is not None
                    and metrics["prefix_normalized_width"] <= risk_gate.threshold,
            }
            for route, accepted in routes.items():
                rows.append({
                    "configuration": config_id, **config, "route_factor": route,
                    "unit": row["name"], "outer_fold": row["fold"],
                    "route": "SET" if accepted else "REFUSE", **metrics,
                    "set_radius": band.radius,
                    "held_suffix_used_for_band_or_route": False,
                })
    return rows


def _summarize_ablation(detail):
    rows = []
    for keys, group in detail.groupby([
            "configuration", "dynamics", "bias", "shape", "model_set",
            "knee", "route_factor"]):
        accepted = group[group.route == "SET"]
        rows.append({
            **dict(zip([
                "configuration", "dynamics", "bias", "shape", "model_set",
                "knee", "route_factor"], keys)),
            "n_physical_units": len(group), "n_SET": len(accepted),
            "acceptance": len(accepted) / len(group),
            "accepted_complete_coverage": (
                float(accepted.complete_coverage.mean()) if len(accepted) else np.nan),
            "unconditional_covered_and_SET": float(
                (group.complete_coverage & (group.route == "SET")).mean()),
            "median_prefix_normalized_width_SET": (
                float(accepted.prefix_normalized_width.median())
                if len(accepted) else np.nan),
            "median_suffix_normalized_width_SET": (
                float(accepted.suffix_normalized_width.median())
                if len(accepted) else np.nan),
        })
    return pd.DataFrame(rows)


def _ablation_main_effects(summary):
    rows = []
    factorial = summary[summary.configuration.str.startswith("factorial_")]
    for factor in ("dynamics", "bias", "shape", "model_set", "knee", "route_factor"):
        for level, group in factorial.groupby(factor):
            rows.append({
                "factor": factor, "level": level,
                "configurations": group.configuration.nunique(),
                "mean_acceptance_across_configurations": float(group.acceptance.mean()),
                "mean_accepted_coverage_across_configurations": float(
                    group.accepted_complete_coverage.mean()),
                "mean_median_suffix_width_across_configurations": float(
                    group.median_suffix_normalized_width_SET.mean()),
            })
    return pd.DataFrame(rows)


def _ablation_pair_bootstrap(detail):
    full_id = "reference_full"
    removals = {
        "remove_dynamics_adaptation": "remove_dynamics",
        "remove_bias": "remove_bias",
        "remove_shape": "remove_shape",
        "single_model": "remove_rashomon",
        "remove_knee": "remove_knee",
    }
    rows = []
    view = detail[detail.route_factor == "always_set"]
    full = view[view.configuration == full_id].set_index("unit")
    for label, config_id in removals.items():
        comparator = view[view.configuration == config_id].set_index("unit").loc[full.index]
        for metric in ("complete_coverage", "suffix_normalized_width"):
            result = paired_unit_bootstrap(
                full[metric].astype(float), comparator[metric].astype(float),
                replicates=2000, seed=SEED)
            rows.append({"comparison": label, "metric": metric, **result})
    return pd.DataFrame(rows)


def _target_ablation(configs, folds, held, bank):
    cohort = build_observation_cohort(connected=True, seed=20260723)
    units = {unit.name: unit for unit in cohort.units}
    target_names = sorted(folds[0]["target_results"])
    rows = []
    for config_id, config in configs.items():
        calibration = _configuration_records(config, folds, held, bank)
        for target in target_names:
            candidate_low, candidate_high = [], []
            structural_low, structural_high = [], []
            for calibration_row in calibration:
                fold = calibration_row["fold"]
                meta = folds[fold]["target_results"][target]
                stored = bank[fold]["target"][target]
                low, high, scale = _variant_path(meta, stored, **config)
                candidate_low.append(low - calibration_row["score"] * scale)
                candidate_high.append(high + calibration_row["score"] * scale)
                structural_low.append(low)
                structural_high.append(high)
            band = strict_cvplus_band(
                candidate_low, candidate_high,
                structural_lower=structural_low, structural_upper=structural_high,
                scenario_lower=structural_low, scenario_upper=structural_high,
                calibration_scores=[value["score"] for value in calibration],
                alpha=ALPHA)
            unit = units[target]
            start = _prefix_length(unit)
            truth = np.asarray(unit.observations[start:], float)
            metrics = band_metrics(
                truth, band.lower, band.upper,
                prefix_scale=max(float(abs(np.median(unit.observations[:start]))), .10),
                suffix_normalizer=max(float(np.ptp(truth)), .05))
            rows.append({
                "configuration": config_id, "target": target, **metrics,
                "target_suffix_used_for_selection": False,
                "target_suffix_used_for_scoring_only": True,
            })
    return pd.DataFrame(rows)


def write_t62(folds, held, bank):
    factor_levels = {
        "dynamics": ("none", "scale", "scale_warp"),
        "bias": ("none", "constant", "quadratic_horizon"),
        "shape": ("constant", "linear_horizon", "learned_shape"),
        "model_set": ("single_validation_best", "coherent_rashomon"),
        "knee": ("none", "fixed_union_55_65_75"),
    }
    configs = {}
    for index, values in enumerate(product(*factor_levels.values())):
        configs[f"factorial_{index:03d}"] = dict(zip(factor_levels, values))
    reference = {
        "dynamics": "validation_selected", "bias": "quadratic_horizon",
        "shape": "learned_shape", "model_set": "coherent_rashomon",
        "knee": "fixed_union_55_65_75",
    }
    comparisons = {
        "reference_full": reference,
        "remove_dynamics": {**reference, "dynamics": "none"},
        "remove_bias": {**reference, "bias": "none"},
        "remove_shape": {**reference, "shape": "constant"},
        "remove_rashomon": {**reference, "model_set": "single_validation_best"},
        "remove_knee": {**reference, "knee": "none"},
    }
    configs.update(comparisons)
    detail_rows = []
    for index, (config_id, config) in enumerate(configs.items(), 1):
        records = _configuration_records(config, folds, held, bank)
        detail_rows.extend(_honest_config_decisions(config_id, config, records))
        if index % 25 == 0:
            print("ablation configurations", index, "/", len(configs))
    detail = pd.DataFrame(detail_rows)
    summary = _summarize_ablation(detail)
    main_effects = _ablation_main_effects(summary)
    paired = _ablation_pair_bootstrap(detail)
    targets = _target_ablation(comparisons, folds, held, bank)
    audit = pd.DataFrame([
        row for output in bank for row in output["audit_rows"]])
    provenance = pd.DataFrame([{
        "status": "post-unlock complete frozen-factor mechanism ablation",
        "factorial_configurations": 108,
        "reference_and_one_factor_configs": 6,
        "route_levels": 3, "physical_OOF_units": 19,
        "target_units_scoring_only": 6,
        "target_suffix_used_for_configuration_or_route_selection": False,
        "meta_bias_and_shape_frozen_from_T59": True,
        "dynamics_and_model_set_refitted_inside_outer_development": True,
        "bootstrap_unit": "physical trajectory", "bootstrap_replicates": 2000,
    }])
    with pd.ExcelWriter(T62) as writer:
        audit.to_excel(writer, sheet_name="engine_selection_audit", index=False)
        detail.to_excel(writer, sheet_name="OOF_factorial_detail", index=False)
        summary.to_excel(writer, sheet_name="configuration_summary", index=False)
        main_effects.to_excel(writer, sheet_name="main_effects", index=False)
        paired.to_excel(writer, sheet_name="paired_bootstrap", index=False)
        targets.to_excel(writer, sheet_name="target_scoring_only", index=False)
        provenance.to_excel(writer, sheet_name="provenance", index=False)
    return detail, summary, main_effects, paired, targets


def plot_t62(summary, paired):
    labels = ["reference_full", "remove_dynamics", "remove_bias", "remove_shape",
              "remove_rashomon", "remove_knee"]
    view = summary[(summary.configuration.isin(labels))
                   & (summary.route_factor == "always_set")].set_index(
                       "configuration").reindex(labels)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35))
    axes[0].scatter(view.median_suffix_normalized_width_SET,
                    view.accepted_complete_coverage, s=55)
    offsets = {
        "reference_full": (8, 25), "remove_dynamics": (-12, -24),
        "remove_bias": (5, 4), "remove_shape": (18, -34),
        "remove_rashomon": (24, 4), "remove_knee": (-2, 5),
    }
    short = {
        "reference_full": "full", "remove_dynamics": "-adaptation",
        "remove_bias": "-bias", "remove_shape": "-shape",
        "remove_rashomon": "single model", "remove_knee": "-knee",
    }
    for name, row in view.iterrows():
        axes[0].annotate(short[name],
                         (row.median_suffix_normalized_width_SET,
                          row.accepted_complete_coverage),
                         xytext=offsets[name], textcoords="offset points", fontsize=7,
                         arrowprops=dict(arrowstyle="-", color="0.5", lw=.4))
    axes[0].set_xlabel("median suffix-normalized width")
    axes[0].set_ylabel("complete-path coverage")
    axes[0].set_title("A  One-factor mechanism removal")
    width = paired[paired.metric == "suffix_normalized_width"]
    y = np.arange(len(width))
    axes[1].errorbar(
        width.mean_difference_full_minus_comparator, y,
        xerr=[width.mean_difference_full_minus_comparator - width.lower_95,
              width.upper_95 - width.mean_difference_full_minus_comparator],
        fmt="o", capsize=3)
    axes[1].axvline(0, color="0.4", lw=.8)
    axes[1].set_yticks(y, width.comparison.str.replace("remove_", "-"), fontsize=7)
    axes[1].set_xlabel("paired width difference: full - comparator")
    axes[1].set_title("B  Physical-unit bootstrap")
    fig.tight_layout()
    fig.savefig(F49, dpi=600, bbox_inches="tight")
    plt.close(fig)


def _custom_records(held, bank, category, label):
    rows = []
    for row in held:
        prediction = bank[row["fold"]]["held"][row["name"]][category][label]
        start = int(row["suffix_start"])
        low = np.asarray(prediction["scenario_lower"][start:], float) + row["bias"]
        high = np.asarray(prediction["scenario_upper"][start:], float) + row["bias"]
        scale = np.maximum(np.asarray(row["scale"], float), 1e-6)
        truth = np.asarray(row["truth"][start:], float)
        rows.append({
            "name": row["name"], "fold": row["fold"], "truth": truth,
            "low": low, "high": high, "scale": scale,
            "score": trajectory_nonconformity(truth, low, high, scale),
            "prefix_scale": row["prefix_scale"],
            "suffix_scale": max(float(np.ptp(truth)), .05),
        })
    return rows


def _target_band_from_records(target, records, folds, bank, *, category, label,
                              omit_unit=None):
    candidate_low, candidate_high, structural_low, structural_high, scores = (
        [], [], [], [], [])
    for calibration in records:
        if calibration["name"] == omit_unit:
            continue
        fold = calibration["fold"]
        meta = folds[fold]["target_results"][target]
        prediction = bank[fold]["target"][target][category][label]
        start = int(meta["suffix_start"])
        low = np.asarray(prediction["scenario_lower"][start:], float) + meta["bias"]
        high = np.asarray(prediction["scenario_upper"][start:], float) + meta["bias"]
        scale = np.maximum(np.asarray(meta["scale"], float), 1e-6)
        candidate_low.append(low - calibration["score"] * scale)
        candidate_high.append(high + calibration["score"] * scale)
        structural_low.append(low)
        structural_high.append(high)
        scores.append(calibration["score"])
    return strict_cvplus_band(
        candidate_low, candidate_high,
        structural_lower=structural_low, structural_upper=structural_high,
        scenario_lower=structural_low, scenario_upper=structural_high,
        calibration_scores=scores, alpha=ALPHA)


def _score_custom_targets(records, folds, bank, *, category, label):
    cohort = build_observation_cohort(connected=True, seed=20260723)
    units = {unit.name: unit for unit in cohort.units}
    rows = []
    for target in sorted(folds[0]["target_results"]):
        band = _target_band_from_records(
            target, records, folds, bank, category=category, label=label)
        unit = units[target]
        start = _prefix_length(unit)
        truth = np.asarray(unit.observations[start:], float)
        metrics = band_metrics(
            truth, band.lower, band.upper,
            prefix_scale=max(float(abs(np.median(unit.observations[:start]))), .10),
            suffix_normalizer=max(float(np.ptp(truth)), .05))
        rows.append({"target": target, **metrics})
    return rows


def _leave_one_out_targets(reference_records, folds, bank):
    cohort = build_observation_cohort(connected=True, seed=20260723)
    units = {unit.name: unit for unit in cohort.units}
    rows = []
    for omitted in [row["name"] for row in reference_records]:
        for target in sorted(folds[0]["target_results"]):
            band = _target_band_from_records(
                target, reference_records, folds, bank,
                category="tolerances", label="0.10", omit_unit=omitted)
            unit = units[target]
            start = _prefix_length(unit)
            truth = np.asarray(unit.observations[start:], float)
            metrics = band_metrics(
                truth, band.lower, band.upper,
                prefix_scale=max(float(abs(np.median(unit.observations[:start]))), .10),
                suffix_normalizer=max(float(np.ptp(truth)), .05))
            rows.append({
                "omitted_calibration_unit": omitted, "target": target, **metrics,
                "target_suffix_used_for_omission_choice": False,
            })
    return pd.DataFrame(rows)


def _repeated_role_stability(reference_records):
    detail_rows, threshold_rows = [], []
    reference_config = {
        "dynamics": "validation_selected", "bias": "quadratic_horizon",
        "shape": "learned_shape", "model_set": "coherent_rashomon",
        "knee": "fixed_union_55_65_75",
    }
    for repeat, seed in enumerate(range(20260730, 20260750)):
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(reference_records))
        reassigned = []
        for position, index in enumerate(order):
            value = dict(reference_records[index])
            value["fold"] = position % 5
            reassigned.append(value)
        decisions = pd.DataFrame(_honest_config_decisions(
            f"repeat_{repeat:02d}", reference_config, reassigned))
        for route, group in decisions.groupby("route_factor"):
            accepted = group[group.route == "SET"]
            detail_rows.append({
                "repeat": repeat, "seed": seed, "route_factor": route,
                "acceptance": float((group.route == "SET").mean()),
                "accepted_coverage": (
                    float(accepted.complete_coverage.mean()) if len(accepted) else np.nan),
                "median_suffix_width": (
                    float(accepted.suffix_normalized_width.median())
                    if len(accepted) else np.nan),
            })
        for roles in five_fold_role_rotations():
            calibration = [row for row in reassigned
                           if row["fold"] in roles.set_calibration_folds]
            gate = [row for row in reassigned
                    if row["fold"] in roles.gate_selection_folds]
            scores = [row["score"] for row in calibration]
            gate_metrics = []
            for row in gate:
                band = split_trajectory_band(
                    row["low"], row["high"], row["scale"], scores, alpha=ALPHA)
                gate_metrics.append(band_metrics(
                    row["truth"], band.lower, band.upper,
                    prefix_scale=row["prefix_scale"],
                    suffix_normalizer=row["suffix_scale"]))
            gate_certificate, _ = select_risk_controlled_gate(
                [row["prefix_normalized_width"] for row in gate_metrics],
                [row["complete_coverage"] for row in gate_metrics],
                mode="slack", alpha=ALPHA, delta=DELTA)
            threshold_rows.append({
                "repeat": repeat, "seed": seed, "held_fold": roles.held_fold,
                "slack_threshold": gate_certificate.threshold,
                "gate_accepted_units": gate_certificate.accepted_units,
                "epsilon": gate_certificate.epsilon,
            })
    return pd.DataFrame(detail_rows), pd.DataFrame(threshold_rows)


def _bootstrap_stability(reference_detail, replicates=2000):
    rng = np.random.default_rng(SEED)
    rows = []
    for route, group in reference_detail.groupby("route_factor"):
        values = group.reset_index(drop=True)
        estimates = []
        for _ in range(replicates):
            sample = values.iloc[rng.integers(0, len(values), len(values))]
            accepted = sample[sample.route == "SET"]
            estimates.append((
                float((sample.route == "SET").mean()),
                float(accepted.complete_coverage.mean()) if len(accepted) else np.nan,
                float(accepted.suffix_normalized_width.median()) if len(accepted) else np.nan,
            ))
        estimates = np.asarray(estimates)
        for index, metric in enumerate(("acceptance", "accepted_coverage", "median_width")):
            finite = estimates[:, index][np.isfinite(estimates[:, index])]
            rows.append({
                "route_factor": route, "metric": metric,
                "estimate": float(np.nanmean(estimates[:, index])),
                "lower_95": float(np.quantile(finite, .025)) if len(finite) else np.nan,
                "upper_95": float(np.quantile(finite, .975)) if len(finite) else np.nan,
                "bootstrap_replicates": replicates,
                "n_physical_units": len(values),
            })
    return pd.DataFrame(rows)


def write_t63(folds, held, bank, ablation_detail):
    reference_records = _custom_records(held, bank, "tolerances", "0.10")
    loo = _leave_one_out_targets(reference_records, folds, bank)
    repeats, thresholds = _repeated_role_stability(reference_records)
    sensitivity_rows, target_rows = [], []
    for category, labels in (
        ("tolerances", ("0.05", "0.10", "0.15", "0.20")),
        ("knee_grids", ("early_50_60_70", "default_55_65_75", "late_60_70_80")),
    ):
        for label in labels:
            records = _custom_records(held, bank, category, label)
            config = {
                "dynamics": "validation_selected", "bias": "quadratic_horizon",
                "shape": "learned_shape", "model_set": "coherent_rashomon",
                "knee": label,
            }
            decisions = pd.DataFrame(_honest_config_decisions(
                f"{category}_{label}", config, records))
            for route, group in decisions.groupby("route_factor"):
                accepted = group[group.route == "SET"]
                sensitivity_rows.append({
                    "axis": category, "level": label, "route_factor": route,
                    "acceptance": float((group.route == "SET").mean()),
                    "accepted_coverage": (
                        float(accepted.complete_coverage.mean())
                        if len(accepted) else np.nan),
                    "median_suffix_width": (
                        float(accepted.suffix_normalized_width.median())
                        if len(accepted) else np.nan),
                })
            for row in _score_custom_targets(
                    records, folds, bank, category=category, label=label):
                target_rows.append({"axis": category, "level": label, **row,
                                    "target_suffix_used_for_level_selection": False})
    reference_detail = ablation_detail[
        ablation_detail.configuration == "reference_full"]
    bootstrap = _bootstrap_stability(reference_detail)
    target_dependence = (loo.groupby("target", as_index=False)
                         .agg(LOO_calibrations=("omitted_calibration_unit", "count"),
                              coverage_fraction=("complete_coverage", "mean"),
                              median_width=("suffix_normalized_width", "median"),
                              minimum_width=("suffix_normalized_width", "min"),
                              maximum_width=("suffix_normalized_width", "max")))
    provenance = pd.DataFrame([{
        "status": "post-unlock small-sample stability; repeats are not replicates",
        "physical_calibration_units": 19, "target_units": 6,
        "LOO_target_checks": len(loo),
        "LOO_checks_counted_as_independent_units": False,
        "repeated_role_splits": 20, "repeats_counted_as_units": False,
        "rashomon_tolerances": "0.05;0.10;0.15;0.20",
        "knee_grids": "None/50/60/70;None/55/65/75;None/60/70/80",
        "bootstrap_replicates": 2000, "bootstrap_unit": "physical trajectory",
        "target_suffix_used_for_sensitivity_level_selection": False,
    }])
    with pd.ExcelWriter(T63) as writer:
        loo.to_excel(writer, sheet_name="target_LOO_calibration", index=False)
        target_dependence.to_excel(writer, sheet_name="target_LOO_summary", index=False)
        repeats.to_excel(writer, sheet_name="repeated_role_splits", index=False)
        thresholds.to_excel(writer, sheet_name="threshold_stability", index=False)
        pd.DataFrame(sensitivity_rows).to_excel(
            writer, sheet_name="tolerance_knee_OOF", index=False)
        pd.DataFrame(target_rows).to_excel(
            writer, sheet_name="tolerance_knee_targets", index=False)
        bootstrap.to_excel(writer, sheet_name="unit_bootstrap", index=False)
        provenance.to_excel(writer, sheet_name="provenance", index=False)
    return (loo, target_dependence, repeats, thresholds,
            pd.DataFrame(sensitivity_rows), pd.DataFrame(target_rows), bootstrap)


def plot_t63(target_dependence, sensitivity, thresholds):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.7))
    axes[0].bar(target_dependence.target, target_dependence.coverage_fraction,
                color="#2A9D8F")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", labelrotation=30, labelsize=8)
    axes[0].set_ylabel("fraction of 19 LOO calibrations covered")
    axes[0].set_title("A  Target leave-one-unit-out")
    always = sensitivity[sensitivity.route_factor == "always_set"]
    x = np.arange(len(always))
    axes[1].plot(x, always.accepted_coverage, marker="o", label="coverage")
    axes[1].plot(x, always.median_suffix_width, marker="s", label="median width")
    axes[1].set_xticks(x, always.level, rotation=30, ha="right", fontsize=7)
    axes[1].set_title("B  Tolerance and knee sensitivity")
    axes[1].legend(frameon=False, fontsize=7)
    finite = thresholds[np.isfinite(thresholds.slack_threshold)]
    axes[2].hist(finite.slack_threshold, bins=np.arange(0, 1.06, .05),
                 color="#457B9D", edgecolor="white")
    axes[2].set_xlabel("selected slack threshold")
    axes[2].set_ylabel("role-split count")
    axes[2].set_title("C  Gate instability across 20 splits")
    fig.tight_layout()
    fig.savefig(F50, dpi=600, bbox_inches="tight")
    plt.close(fig)


def _real_crossfit_decisions(units):
    rows = []
    for domain, domain_rows in units.groupby("domain"):
        domain_rows = domain_rows.reset_index(drop=True)
        for held_index, held in domain_rows.iterrows():
            train = domain_rows.drop(index=held_index)
            enough = len(train) >= 5
            train_scale = max(float(np.nanmedian(train.prefix_score)), 1e-8) if len(train) else 1.0
            train_widths = np.asarray(train.prefix_score / train_scale, float)
            train_covered = ~np.asarray(train.catastrophic, bool)
            if enough and np.isfinite(train_widths).all():
                strict, _ = select_risk_controlled_gate(
                    train_widths, train_covered, mode="strict",
                    minimum_acceptance=.30)
                slack, _ = select_risk_controlled_gate(
                    train_widths, train_covered, mode="slack",
                    minimum_acceptance=.30)
                held_score = float(held.prefix_score / train_scale)
                strict_accept = strict.threshold is not None and held_score <= strict.threshold
                slack_accept = slack.threshold is not None and held_score <= slack.threshold
                target_acceptance = float(train.router_point.mean())
                matched_threshold = float(np.quantile(
                    train_widths, min(max(target_acceptance, 0.0), 1.0)))
                matched_accept = held_score <= matched_threshold
            else:
                strict = slack = None
                held_score = np.nan
                strict_accept = slack_accept = matched_accept = False
            available_ood = np.isfinite(held.normalized_prefix_score)
            policies = {
                "Always POINT": True,
                "Frozen identification": bool(held.router_point),
                "Cross-fit matched prefix": bool(matched_accept),
                "Cross-fit strict RCPS": bool(strict_accept),
                "Cross-fit slack risk": bool(slack_accept),
                "Archived OOD/support": (
                    bool(held.normalized_prefix_score <= 1.0) if available_ood else None),
                "Conformal-only SET": False,
            }
            for policy, accepted in policies.items():
                rows.append({
                    "domain": domain, "family": held.family, "unit": held.unit,
                    "policy": policy, "policy_available": accepted is not None,
                    "point_accepted": bool(accepted) if accepted is not None else False,
                    "error": held.error, "catastrophic": bool(held.catastrophic),
                    "certificate_licensed_point": bool(held.router_point),
                    "accepted_without_certificate": (
                        bool(accepted) and not bool(held.router_point)
                        if accepted is not None else np.nan),
                    "set_coverage": held.set_coverage, "set_width": held.set_width,
                    "crossfit_prefix_score": held_score,
                    "held_outcome_used_for_policy": False,
                })
    return pd.DataFrame(rows)


def _real_summary(decisions):
    rows = []
    available = decisions[decisions.policy_available]
    for (domain, policy), group in available.groupby(["domain", "policy"]):
        accepted = group[group.point_accepted]
        rows.append({
            "domain": domain, "policy": policy, "n_physical_units": len(group),
            "point_acceptance": float(group.point_accepted.mean()),
            "selective_risk": float(accepted.error.mean()) if len(accepted) else np.nan,
            "catastrophic_point_rate": (
                float(accepted.catastrophic.mean()) if len(accepted) else np.nan),
            "certificate_licensed_point_rate": float(
                (group.point_accepted & group.certificate_licensed_point).mean()),
            "accepted_without_certificate_rate": float(
                group.accepted_without_certificate.fillna(False).mean()),
            "available_set_coverage": float(group.set_coverage.mean()),
            "available_set_width": float(group.set_width.mean()),
        })
    return pd.DataFrame(rows)


def _real_bootstrap(decisions, replicates=2000):
    rng = np.random.default_rng(SEED)
    rows = []
    for (domain, policy), group in decisions[decisions.policy_available].groupby(
            ["domain", "policy"]):
        values = group.reset_index(drop=True)
        estimates = []
        for _ in range(replicates):
            sample = values.iloc[rng.integers(0, len(values), len(values))]
            accepted = sample[sample.point_accepted]
            estimates.append((
                float(accepted.error.mean()) if len(accepted) else np.nan,
                float(accepted.catastrophic.mean()) if len(accepted) else np.nan,
            ))
        estimates = np.asarray(estimates)
        for index, metric in enumerate(("selective_risk", "catastrophic_point_rate")):
            finite = estimates[:, index][np.isfinite(estimates[:, index])]
            rows.append({
                "domain": domain, "policy": policy, "metric": metric,
                "lower_95": float(np.quantile(finite, .025)) if len(finite) else np.nan,
                "upper_95": float(np.quantile(finite, .975)) if len(finite) else np.nan,
                "bootstrap_replicates": replicates,
                "n_physical_units": len(values),
            })
    return pd.DataFrame(rows)


def write_t64():
    source = os.path.join(C.TAB_DIR, "T56_real_domain_decision_utility.xlsx")
    units = pd.read_excel(source, sheet_name="physical_units")
    decisions = _real_crossfit_decisions(units)
    summary = _real_summary(decisions)
    bootstrap = _real_bootstrap(decisions)
    loss_rows = []
    for cost in REFUSAL_COSTS:
        for (domain, policy), group in decisions[decisions.policy_available].groupby(
                ["domain", "policy"]):
            loss = np.where(group.point_accepted, np.square(group.error), cost)
            oracle = np.minimum(np.square(group.error), cost)
            loss_rows.append({
                "domain": domain, "policy": policy, "refusal_cost": cost,
                "mean_loss": float(np.mean(loss)),
                "realized_oracle_loss": float(np.mean(oracle)),
                "decision_regret": float(np.mean(loss - oracle)),
                "n_physical_units": len(group),
            })
    losses = pd.DataFrame(loss_rows)
    inferential = summary[summary.domain != "Tool wear"]
    macro = (inferential.groupby("policy", as_index=False)
             .agg(domains=("domain", "nunique"),
                  macro_point_acceptance=("point_acceptance", "mean"),
                  macro_selective_risk=("selective_risk", "mean"),
                  macro_catastrophic_rate=("catastrophic_point_rate", "mean"),
                  macro_unlicensed_acceptance=("accepted_without_certificate_rate", "mean")))
    availability = pd.DataFrame([
        {"policy": "Ensemble variance", "available": False,
         "reason": "request-level prefix ensemble variance absent in T56 archive"},
        {"policy": "Archived OOD/support", "available": True,
         "reason": "available for battery and controlled PDE rows; absent for bearing/tool rows"},
        {"policy": "Tool inferential cross-fit", "available": False,
         "reason": "one physical tool target cannot train an independent gate"},
    ])
    provenance = pd.DataFrame([{
        "source": "T56 archived one-row-per-physical-unit table",
        "physical_units": len(units), "tool": int((units.domain == "Tool wear").sum()),
        "bearings": int((units.domain == "Bearings").sum()),
        "reaction_diffusion": int((units.domain == "Reaction--diffusion").sum()),
        "batteries": int((units.domain == "Batteries").sum()),
        "held_suffix_error_used_for_policy": False,
        "missing_prefix_uncertainty_reconstructed_from_error": False,
        "macro_average_excludes_descriptive_n1_tool": True,
    }])
    with pd.ExcelWriter(T64) as writer:
        units.to_excel(writer, sheet_name="physical_units", index=False)
        decisions.to_excel(writer, sheet_name="crossfit_decisions", index=False)
        summary.to_excel(writer, sheet_name="domain_summary", index=False)
        macro.to_excel(writer, sheet_name="macro_domain_summary", index=False)
        bootstrap.to_excel(writer, sheet_name="unit_bootstrap", index=False)
        losses.to_excel(writer, sheet_name="refusal_cost_regret", index=False)
        availability.to_excel(writer, sheet_name="baseline_availability", index=False)
        provenance.to_excel(writer, sheet_name="provenance", index=False)
    return decisions, summary, macro, losses


def plot_t61(summary, decisions):
    order = ["always SET", "slack finite-class", "strict RCPS"]
    view = summary.set_index("policy").reindex(order)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    x = np.arange(len(view))
    axes[0].bar(x - .18, view.acceptance, width=.36, label="acceptance")
    axes[0].bar(x + .18, view.accepted_complete_coverage.fillna(0), width=.36,
                label="accepted coverage")
    axes[0].set_xticks(x, ["always", "slack", "strict"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("A  Honest post-route audit")
    axes[0].legend(frameon=False, fontsize=8)
    slack = decisions[decisions.policy == "slack finite-class"]
    accepted = slack.route == "SET"
    axes[1].scatter(slack.loc[~accepted, "prefix_normalized_width"],
                    slack.loc[~accepted, "complete_coverage"].astype(int),
                    color="#457B9D", s=42, label="REFUSE")
    axes[1].scatter(slack.loc[accepted, "prefix_normalized_width"],
                    slack.loc[accepted, "complete_coverage"].astype(int),
                    color="#D1495B", s=42, label="SET")
    axes[1].set_xlabel("prefix-normalized width")
    axes[1].set_ylabel("complete-path coverage")
    axes[1].set_title("B  Held physical-unit decisions")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(F48, dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_t64(summary, losses):
    policies = ["Always POINT", "Frozen identification", "Cross-fit matched prefix",
                "Cross-fit slack risk", "Cross-fit strict RCPS"]
    view = summary[summary.policy.isin(policies)]
    domains = list(view.domain.drop_duplicates())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    colors = {
        "Batteries": "#0072B2", "Bearings": "#E69F00",
        "Reaction--diffusion": "#009E73", "Tool wear": "#CC79A7",
    }
    policy_codes = {
        "Always POINT": "AP", "Frozen identification": "FI",
        "Cross-fit matched prefix": "MP", "Cross-fit slack risk": "SR",
        "Cross-fit strict RCPS": "RCPS",
    }
    finite = view[np.isfinite(view.selective_risk)].copy()
    policy_rank = {policy: index for index, policy in enumerate(policies)}
    for (domain, acceptance, risk), group in finite.groupby(
            ["domain", "point_acceptance", "selective_risk"], sort=False):
        group = group.sort_values("policy", key=lambda values: values.map(policy_rank))
        label = "/".join(policy_codes[value] for value in group.policy)
        axes[0].scatter(
            acceptance, risk, marker="o", color=colors[domain], s=48,
            edgecolor="white", linewidth=.6, zorder=3,
        )
        right_edge = acceptance >= .98
        offset = ((-4, -10) if right_edge else (4, -10)) if risk > .56 else (
            (-4, 4) if right_edge else (4, 4))
        axes[0].annotate(label, (acceptance, risk), xytext=offset,
                         textcoords="offset points", fontsize=7.2,
                         color="#333333", clip_on=False,
                         ha="right" if right_edge else "left")
    axes[0].set_xlabel("point acceptance")
    axes[0].set_ylabel("selective normalized RMSE")
    axes[0].set_title("A  Cross-fitted real-unit utility")
    domain_handles = [Line2D([0], [0], marker="o", linestyle="none",
                             color=colors[domain], label=domain)
                      for domain in domains]
    axes[0].legend(handles=domain_handles, frameon=False, fontsize=7.2,
                   loc="upper left", ncol=2, title="Domain",
                   title_fontsize=7)
    axes[0].set_xlim(0.10, 1.13)
    cost = losses[losses.refusal_cost == .25]
    pivot = cost.pivot(index="policy", columns="domain", values="decision_regret")
    pivot = pivot.reindex([p for p in policies if p in pivot.index])
    pivot.plot(kind="bar", ax=axes[1], width=.8,
               color=[colors[domain] for domain in pivot.columns])
    axes[1].set_ylabel("decision regret at refusal cost 0.25")
    axes[1].set_yscale("symlog", linthresh=.03)
    axes[1].set_title("B  Physical-unit realized regret")
    axes[1].tick_params(axis="x", labelrotation=25, labelsize=6.5)
    axes[1].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(F51, dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    folds, held = load_t59_cache()
    certificates, decisions, route_summary, target_consensus = write_t61(folds, held)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bank = load_or_fit_ablation_bank(folds, device)
    ablation_detail, ablation_summary, main_effects, paired, targets = write_t62(
        folds, held, bank)
    loo, target_dependence, repeats, thresholds, sensitivity, sensitivity_targets, bootstrap = write_t63(
        folds, held, bank, ablation_detail)
    real_decisions, real_summary, macro, losses = write_t64()
    plot_t61(route_summary, decisions)
    plot_t62(ablation_summary, paired)
    plot_t63(target_dependence, sensitivity, thresholds)
    plot_t64(real_summary, losses)
    print("T61 route summary")
    print(route_summary.to_string(index=False))
    print("T61 target consensus")
    print(target_consensus.to_string(index=False))
    print("T64 macro summary")
    print(macro.to_string(index=False))
    for path in (T61, T62, T63, T64, F48, F49, F50, F51):
        print("saved:", path)


if __name__ == "__main__":
    main()
