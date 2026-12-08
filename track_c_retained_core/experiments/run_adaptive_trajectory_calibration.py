"""Strict nested OOF/CV+ calibration with prefix-adaptive dynamics.

The six controlled targets are already unlocked.  Their suffixes are not read
until all five outer-fold target predictions, cross-fitted meta-models, CV+ bands,
and the OOF-selected action threshold have been frozen in memory.
"""
from __future__ import annotations

import os
import pickle
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import beta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from drift.adaptive_trajectory_calibration import (
    BiasDifficultyShapeModel, CalibrationRecord, adapt_prefix_dynamics,
    learn_rate_prior, prefix_features, select_width_threshold,
    strict_cvplus_band, trajectory_nonconformity,
)
from drift.joint_observation_state import (
    ObservationCohort, build_observation_cohort, fit_joint_state_bridge,
    hide_future_controls,
)


T59 = os.path.join(C.TAB_DIR, "T59_prefix_adaptive_cvplus.xlsx")
T60 = os.path.join(C.TAB_DIR, "T60_adaptive_set_router_frontier.xlsx")
F46 = os.path.join(C.FIG_DIR, "F46_adaptive_calibration_diagnostics.png")
F47 = os.path.join(C.FIG_DIR, "F47_adaptive_width_coverage_frontier.png")
CACHE_DIR = Path(C.CACHE_DIR) / "adaptive_cvplus_nested"

SEED = 20260725
PREFIX_FRACTION = 0.20
ALPHA = 0.10
RASHOMON_RELATIVE_TOLERANCE = 0.10
CACHE_VERSION = 2
KNEE_TIMES = (None, 55, 65, 75)
PROVENANCE = (
    "post-unlock strict nested physical-trajectory OOF/CV+ audit; six target "
    "suffixes excluded from all fitting, selection, calibration, and routing"
)

ENGINE_SPECS = (
    dict(label="quadratic robust seed23", quadratic=True, robust=True, seed=20260723),
    dict(label="quadratic robust seed24", quadratic=True, robust=True, seed=20260724),
    dict(label="quadratic Gaussian seed23", quadratic=True, robust=False, seed=20260723),
    dict(label="affine robust seed23", quadratic=False, robust=True, seed=20260723),
)
ADAPTATION_SPECS = (
    ("none", 0.0), ("scale", 0.25), ("scale", 1.0),
    ("scale_warp", 0.25), ("scale_warp", 1.0),
)


def _prefix_length(unit) -> int:
    return int(round(PREFIX_FRACTION * len(unit.observations)))


def _unit_map(cohort):
    return {unit.name: unit for unit in cohort.units}


def _hidden_unit(unit):
    prefix = _prefix_length(unit)
    return replace(unit, controls=hide_future_controls(unit, prefix))


def _role_cohort(base, train_names, validation_names):
    units = _unit_map(base)
    selected = []
    for name in train_names:
        selected.append(replace(units[name], role="train"))
    for name in validation_names:
        selected.append(replace(_hidden_unit(units[name]), role="validation"))
    return ObservationCohort(
        units=tuple(selected), protocol_effects=base.protocol_effects,
        true_bridge_quadratic=base.true_bridge_quadratic,
        connected=base.connected, contaminated=base.contaminated)


def _inner_validation(names, count, offset):
    ordered = list(names)
    indices = [((offset + j * max(1, len(ordered) // count)) % len(ordered))
               for j in range(count)]
    chosen = []
    for index in indices:
        if ordered[index] not in chosen:
            chosen.append(ordered[index])
    for name in ordered:
        if len(chosen) >= count:
            break
        if name not in chosen:
            chosen.append(name)
    return chosen


def _validation_loss(model, prior, mode, strength, units, device):
    errors = []
    for raw_unit in units:
        unit = _hidden_unit(raw_unit)
        prefix = _prefix_length(unit)
        prediction = adapt_prefix_dynamics(
            model, unit, prefix_length=prefix, prior=prior, mode=mode,
            prior_strength=strength, device=device)
        errors.extend(np.square(
            unit.observations[prefix:] - prediction.observation[prefix:]))
    return float(np.sqrt(np.mean(errors)))


def select_rashomon_ensemble(base, development_names, *, tag, device):
    units = _unit_map(base)
    n_validation = max(2, min(3, len(development_names) // 5))
    stable_offset = sum((index + 1) * ord(character)
                        for index, character in enumerate(tag))
    validation_names = _inner_validation(
        development_names, n_validation, stable_offset % len(development_names))
    train_names = [name for name in development_names if name not in validation_names]
    fit_cohort = _role_cohort(base, train_names, validation_names)
    candidates, engine_best = [], []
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
        adaptation_rows = []
        for mode, strength in ADAPTATION_SPECS:
            loss = _validation_loss(
                fit.model, priors[mode], mode, strength,
                [units[name] for name in validation_names], device)
            row = {
                "tag": tag, "engine": spec["label"], "mode": mode,
                "prior_strength": strength, "validation_RMSE": loss,
                "model_early_stop_RMSE": fit.validation_rmse,
                "epochs": fit.epochs_trained,
                "train_units": ";".join(train_names),
                "validation_units": ";".join(validation_names),
                "target_suffix_used": False,
            }
            candidates.append(row)
            adaptation_rows.append((loss, mode, strength, priors[mode]))
        loss, mode, strength, prior = min(adaptation_rows, key=lambda value: value[0])
        engine_best.append({
            "spec": spec, "fit": fit, "prior": prior, "mode": mode,
            "strength": strength, "validation_RMSE": loss,
            "train_names": tuple(train_names),
            "validation_names": tuple(validation_names),
        })
    best = min(member["validation_RMSE"] for member in engine_best)
    retained = [member for member in engine_best
                if member["validation_RMSE"] <= best * (1.0 + RASHOMON_RELATIVE_TOLERANCE)]
    if not retained:
        retained = [min(engine_best, key=lambda member: member["validation_RMSE"])]
    retained_labels = {member["spec"]["label"] for member in retained}
    for row in candidates:
        row["engine_adaptation_best"] = any(
            member["spec"]["label"] == row["engine"]
            and member["mode"] == row["mode"]
            and member["strength"] == row["prior_strength"]
            for member in engine_best)
        row["rashomon_retained"] = row["engine"] in retained_labels and row["engine_adaptation_best"]
        row["rashomon_relative_tolerance"] = RASHOMON_RELATIVE_TOLERANCE
    return retained, candidates


def _member_prediction(member, unit, device, controls=None):
    prefix = _prefix_length(unit)
    hidden = hide_future_controls(unit, prefix) if controls is None else controls
    return adapt_prefix_dynamics(
        member["fit"].model, unit, prefix_length=prefix,
        prior=member["prior"], mode=member["mode"],
        prior_strength=member["strength"], controls=hidden, device=device)


def prediction_bundle(base, members, unit, device):
    prefix = _prefix_length(unit)
    hidden = hide_future_controls(unit, prefix)
    predictions = [_member_prediction(member, unit, device, hidden) for member in members]
    base_paths = np.stack([prediction.observation for prediction in predictions])
    scenario_paths = []
    for member in members:
        for knee_time in KNEE_TIMES:
            controls = hidden.copy()
            if knee_time is not None:
                controls[max(prefix, knee_time - 3):, -1] = 1.0
            scenario_paths.append(
                _member_prediction(member, unit, device, controls).observation)
    scenario_paths = np.stack(scenario_paths)
    source_names = sorted({name for member in members for name in member["train_names"]})
    units = _unit_map(base)
    source_controls = np.asarray([units[name].controls[0, :3] for name in source_names])
    features = prefix_features(
        unit, predictions, prefix_length=prefix, source_controls=source_controls)
    return {
        "center": np.mean(base_paths, axis=0),
        "lower": np.min(base_paths, axis=0),
        "upper": np.max(base_paths, axis=0),
        "scenario_lower": np.min(scenario_paths, axis=0),
        "scenario_upper": np.max(scenario_paths, axis=0),
        "features": features,
        "prefix_scale": max(float(abs(np.median(unit.observations[:prefix]))), 0.10),
        "member_count": len(members),
        "member_labels": ";".join(member["spec"]["label"] for member in members),
        "adaptation_modes": ";".join(member["mode"] for member in members),
        "mean_log_rate_scale": float(np.mean([
            prediction.log_rate_scale for prediction in predictions])),
        "mean_rate_warp": float(np.mean([
            prediction.rate_warp for prediction in predictions])),
        "mean_prefix_RMSE": float(np.mean([
            prediction.prefix_rmse for prediction in predictions])),
    }


def _record(unit, fold, bundle):
    return CalibrationRecord(
        name=unit.name, fold=int(fold), features=bundle["features"],
        truth=np.asarray(unit.observations, float), center=bundle["center"],
        lower=bundle["lower"], upper=bundle["upper"],
        scenario_lower=bundle["scenario_lower"],
        scenario_upper=bundle["scenario_upper"],
        prefix_scale=bundle["prefix_scale"], suffix_start=_prefix_length(unit))


def nested_meta_records(base, outer_development, *, outer_fold, device):
    units = _unit_map(base)
    nested_folds = {
        fold: [name for index, name in enumerate(outer_development) if index % 3 == fold]
        for fold in range(3)}
    records, selection_rows = [], []
    for nested_fold, held_names in nested_folds.items():
        development = [name for name in outer_development if name not in held_names]
        members, rows = select_rashomon_ensemble(
            base, development, tag=f"outer{outer_fold}_nested{nested_fold}",
            device=device)
        selection_rows.extend(rows)
        for name in held_names:
            bundle = prediction_bundle(base, members, units[name], device)
            records.append(_record(units[name], nested_fold, bundle))
    if {record.name for record in records} != set(outer_development):
        raise RuntimeError("nested OOF records do not cover outer development units")
    return records, selection_rows


def run_outer_fold(base, development_names, target_names, fold, held_names, device):
    units = _unit_map(base)
    outer_development = [name for name in development_names if name not in held_names]
    members, outer_selection = select_rashomon_ensemble(
        base, outer_development, tag=f"outer{fold}_final", device=device)
    nested_records, nested_selection = nested_meta_records(
        base, outer_development, outer_fold=fold, device=device)
    meta = BiasDifficultyShapeModel(ridge_alpha=5.0).fit(nested_records)

    held_results = []
    for name in held_names:
        bundle = prediction_bundle(base, members, units[name], device)
        record = _record(units[name], fold, bundle)
        prefix = record.suffix_start
        meta_prediction = meta.predict(record.features, len(record.truth) - prefix)
        lower = record.lower[prefix:] + meta_prediction.bias
        upper = record.upper[prefix:] + meta_prediction.bias
        scenario_lower = record.scenario_lower[prefix:] + meta_prediction.bias
        scenario_upper = record.scenario_upper[prefix:] + meta_prediction.bias
        truth = record.truth[prefix:]
        held_results.append({
            "name": name, "fold": fold, "features": record.features,
            "truth": record.truth, "center": record.center,
            "lower": record.lower, "upper": record.upper,
            "scenario_lower": record.scenario_lower,
            "scenario_upper": record.scenario_upper,
            "prefix_scale": record.prefix_scale, "suffix_start": prefix,
            "bias": meta_prediction.bias, "scale": meta_prediction.scale,
            "score": trajectory_nonconformity(truth, lower, upper, meta_prediction.scale),
            "scenario_score": trajectory_nonconformity(
                truth, scenario_lower, scenario_upper, meta_prediction.scale),
            "predicted_difficulty": meta_prediction.predicted_difficulty,
            **{key: bundle[key] for key in (
                "member_count", "member_labels", "adaptation_modes",
                "mean_log_rate_scale", "mean_rate_warp", "mean_prefix_RMSE")},
        })

    target_results = {}
    for name in target_names:
        bundle = prediction_bundle(base, members, units[name], device)
        prefix = _prefix_length(units[name])
        meta_prediction = meta.predict(bundle["features"], len(units[name].observations) - prefix)
        target_results[name] = {
            **bundle, "bias": meta_prediction.bias, "scale": meta_prediction.scale,
            "predicted_difficulty": meta_prediction.predicted_difficulty,
            "suffix_start": prefix,
        }
    return {
        "version": CACHE_VERSION, "fold": fold, "held_names": held_names,
        "outer_development": outer_development,
        "selection_rows": outer_selection + nested_selection,
        "held_results": held_results, "target_results": target_results,
        "outer_member_count": len(members),
        "outer_member_labels": [member["spec"]["label"] for member in members],
    }


def load_or_run_folds(base, development_names, target_names, device):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fold_outputs = []
    for fold in range(5):
        held = [name for index, name in enumerate(development_names) if index % 5 == fold]
        path = CACHE_DIR / f"fold_{fold}_v{CACHE_VERSION}.pkl"
        if path.exists():
            with path.open("rb") as handle:
                output = pickle.load(handle)
            if output.get("version") == CACHE_VERSION and output.get("held_names") == held:
                print("loaded", path)
                fold_outputs.append(output)
                continue
        print("running outer fold", fold, "held", held)
        output = run_outer_fold(
            base, development_names, target_names, fold, held, device)
        with path.open("wb") as handle:
            pickle.dump(output, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print("saved", path)
        fold_outputs.append(output)
    return fold_outputs


def _split_radius(scores, alpha=ALPHA):
    values = np.sort(np.asarray(scores, float))
    rank = min(int(np.ceil((len(values) + 1) * (1.0 - alpha))), len(values))
    return float(values[rank - 1]), rank


def oof_score_and_route_tables(fold_outputs):
    held = [row for output in fold_outputs for row in output["held_results"]]
    score_rows, band_rows = [], []
    for row in held:
        other = [value for value in held if value["fold"] != row["fold"]]
        q, rank = _split_radius([value["scenario_score"] for value in other])
        start = row["suffix_start"]
        lower = row["scenario_lower"][start:] + row["bias"] - q * row["scale"]
        upper = row["scenario_upper"][start:] + row["bias"] + q * row["scale"]
        truth = row["truth"][start:]
        covered = bool(np.all((truth >= lower) & (truth <= upper)))
        mean_width = float(np.mean(upper - lower))
        prefix_width = mean_width / row["prefix_scale"]
        score_rows.append({
            "unit": row["name"], "outer_fold": row["fold"],
            "base_score": row["score"], "scenario_score": row["scenario_score"],
            "predicted_difficulty": row["predicted_difficulty"],
            "mean_prefix_RMSE": row["mean_prefix_RMSE"],
            "mean_log_rate_scale": row["mean_log_rate_scale"],
            "mean_rate_warp": row["mean_rate_warp"],
            "rashomon_members": row["member_count"],
            "member_labels": row["member_labels"],
            "adaptation_modes": row["adaptation_modes"],
            "suffix_used_by_own_base_or_meta_model": False,
        })
        band_rows.append({
            "unit": row["name"], "outer_fold": row["fold"],
            "calibration_units_excluding_fold": len(other),
            "order_statistic_rank": rank, "radius": q,
            "complete_coverage": covered,
            "point_coverage": float(np.mean((truth >= lower) & (truth <= upper))),
            "mean_width": mean_width,
            "prefix_normalized_width": prefix_width,
            "target_suffix_used_for_band": False,
        })
    bands = pd.DataFrame(band_rows)
    threshold, frontier = select_width_threshold(
        bands.prefix_normalized_width, bands.complete_coverage,
        minimum_coverage=0.90, minimum_acceptance=0.50)
    return held, pd.DataFrame(score_rows), bands, threshold, pd.DataFrame(frontier)


def freeze_target_bands(base, fold_outputs, held_results, target_names):
    units = _unit_map(base)
    frozen = {}
    for target in target_names:
        candidate_lower, candidate_upper = [], []
        scenario_candidate_lower, scenario_candidate_upper = [], []
        structural_lower, structural_upper = [], []
        scenario_lower, scenario_upper = [], []
        point_candidates, prefix_scales = [], []
        for calibration in held_results:
            fold = calibration["fold"]
            target_prediction = fold_outputs[fold]["target_results"][target]
            start = target_prediction["suffix_start"]
            bias = target_prediction["bias"]
            scale = target_prediction["scale"]
            low = target_prediction["lower"][start:] + bias
            high = target_prediction["upper"][start:] + bias
            scenario_low = target_prediction["scenario_lower"][start:] + bias
            scenario_high = target_prediction["scenario_upper"][start:] + bias
            candidate_lower.append(low - calibration["score"] * scale)
            candidate_upper.append(high + calibration["score"] * scale)
            scenario_candidate_lower.append(
                scenario_low - calibration["scenario_score"] * scale)
            scenario_candidate_upper.append(
                scenario_high + calibration["scenario_score"] * scale)
            structural_lower.append(low)
            structural_upper.append(high)
            scenario_lower.append(scenario_low)
            scenario_upper.append(scenario_high)
            point_candidates.append(
                target_prediction["center"][start:] + bias)
            prefix_scales.append(target_prediction["prefix_scale"])
        base_band = strict_cvplus_band(
            candidate_lower, candidate_upper,
            structural_lower=structural_lower, structural_upper=structural_upper,
            scenario_lower=structural_lower, scenario_upper=structural_upper,
            calibration_scores=[value["score"] for value in held_results], alpha=ALPHA)
        scenario_band = strict_cvplus_band(
            scenario_candidate_lower, scenario_candidate_upper,
            structural_lower=structural_lower, structural_upper=structural_upper,
            scenario_lower=scenario_lower, scenario_upper=scenario_upper,
            calibration_scores=[value["scenario_score"] for value in held_results],
            alpha=ALPHA)
        frozen[target] = {
            "base_band": base_band, "scenario_band": scenario_band,
            "point": np.mean(np.stack(point_candidates), axis=0),
            "prefix_scale": float(np.median(prefix_scales)),
            "suffix_start": _prefix_length(units[target]),
            "target_suffix_used_for_any_component": False,
        }
    return frozen


def _binomial_interval(successes, total, alpha=0.05):
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, total - successes + 1))
    upper = 1.0 if successes == total else float(beta.ppf(1 - alpha / 2, successes + 1, total - successes))
    return lower, upper


def score_targets(base, frozen, threshold):
    units = _unit_map(base)
    rows, trajectory_rows, route_rows = [], [], []
    for target, value in frozen.items():
        unit = units[target]
        start = value["suffix_start"]
        truth = np.asarray(unit.observations[start:], float)
        normalizer = max(float(np.ptp(truth)), 0.05)
        for method, band in (
                ("prefix-adaptive Rashomon CV+", value["base_band"]),
                ("prefix-adaptive knee-scenario CV+", value["scenario_band"])):
            covered = (truth >= band.lower) & (truth <= band.upper)
            width = band.upper - band.lower
            rows.append({
                "target": target, "method": method,
                "complete_suffix_coverage": float(np.all(covered)),
                "point_coverage": float(np.mean(covered)),
                "mean_width": float(np.mean(width)),
                "normalized_width": float(np.mean(width) / normalizer),
                "structural_model_width": float(np.mean(
                    band.structural_upper - band.structural_lower)),
                "scenario_width": float(np.mean(
                    band.scenario_upper - band.scenario_lower)),
                "prediction_expansion_width": float(np.mean(width)
                    - np.mean(band.scenario_upper - band.scenario_lower)),
                "tail_rank": band.tail_rank,
                "calibration_units": len(band.calibration_scores),
                "target_suffix_used_for_construction": False,
            })
            for time, lo, hi, observed in zip(
                    np.arange(start, len(unit.observations)), band.lower,
                    band.upper, truth):
                trajectory_rows.append({
                    "target": target, "method": method, "time": int(time),
                    "lower": float(lo), "upper": float(hi),
                    "truth": float(observed),
                })
        scenario = value["scenario_band"]
        prefix_normalized_width = float(np.mean(scenario.upper - scenario.lower)
                                        / value["prefix_scale"])
        accepted = threshold is not None and prefix_normalized_width <= threshold
        route_rows.append({
            "target": target,
            "route": "SET" if accepted else "REFUSE",
            "prefix_normalized_width": prefix_normalized_width,
            "OOF_selected_maximum_width": threshold,
            "complete_suffix_coverage_scoring_only": float(np.all(
                (truth >= scenario.lower) & (truth <= scenario.upper))),
            "target_suffix_used_for_route": False,
        })
    detail = pd.DataFrame(rows)
    summary_rows = []
    for method, group in detail.groupby("method"):
        successes = int(group.complete_suffix_coverage.sum())
        lower, upper = _binomial_interval(successes, len(group))
        summary_rows.append({
            "method": method, "n_targets": len(group),
            "complete_coverage_count": successes,
            "complete_suffix_coverage": successes / len(group),
            "complete_coverage_exact_CI_low": lower,
            "complete_coverage_exact_CI_high": upper,
            "point_coverage": float(group.point_coverage.mean()),
            "median_normalized_width": float(group.normalized_width.median()),
            "mean_normalized_width": float(group.normalized_width.mean()),
            "mean_structural_model_width": float(group.structural_model_width.mean()),
            "mean_scenario_width": float(group.scenario_width.mean()),
            "mean_prediction_expansion_width": float(group.prediction_expansion_width.mean()),
        })
    return detail, pd.DataFrame(summary_rows), pd.DataFrame(trajectory_rows), pd.DataFrame(route_rows)


def compare_t57(new_detail, new_summary):
    old_path = os.path.join(C.TAB_DIR, "T57_estimand_projected_sets.xlsx")
    old = pd.read_excel(old_path, sheet_name="method_summary")
    old = old[old.method.isin([
        "naive parameter-box + pooled conformal",
        "projection + protocol-local conformal",
        "bounded scenario union + max residual"])]
    old_rows = old[["method", "n_targets", "complete_suffix_coverage",
                    "point_coverage", "median_normalized_width",
                    "mean_normalized_width"]].copy()
    old_rows["evidence"] = "T57"
    new_rows = new_summary[["method", "n_targets", "complete_suffix_coverage",
                            "point_coverage", "median_normalized_width",
                            "mean_normalized_width"]].copy()
    new_rows["evidence"] = "T59 strict nested OOF/CV+"
    return pd.concat([old_rows, new_rows], ignore_index=True)


def plot_results(oof_scores, target_detail, target_trajectories, comparison, frontier):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.7))
    axes[0].scatter(oof_scores.mean_prefix_RMSE, oof_scores.scenario_score,
                    c=oof_scores.outer_fold, cmap="viridis", s=35)
    axes[0].set_xlabel("OOF prefix RMSE")
    axes[0].set_ylabel("trajectory nonconformity")
    axes[0].set_title("A  Prefix difficulty and OOF score")
    example = target_trajectories[
        (target_trajectories.target == "PDEC_T04")
        & (target_trajectories.method == "prefix-adaptive knee-scenario CV+")]
    axes[1].fill_between(example.time, example.lower, example.upper,
                         color="#8ECAE6", alpha=.55, label="CV+ set")
    axes[1].plot(example.time, example.truth, color="#D1495B", lw=1.2, label="truth")
    axes[1].set_xlabel("time index")
    axes[1].set_ylabel("observation")
    axes[1].set_title("B  Previously missed target T04")
    axes[1].legend(frameon=False, fontsize=8)
    counts = Counter()
    for value in oof_scores.adaptation_modes:
        counts.update(value.split(";"))
    axes[2].bar(list(counts), list(counts.values()), color="#2A9D8F")
    axes[2].set_ylabel("retained-fold occurrences")
    axes[2].set_title("C  Validation-selected adaptation")
    fig.tight_layout()
    fig.savefig(F46, dpi=600, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].scatter(comparison.median_normalized_width,
                    comparison.complete_suffix_coverage, s=60)
    label_offsets = {
        "prefix-adaptive Rashomon CV+": (8, -14),
        "prefix-adaptive knee-scenario CV+": (8, 10),
    }
    for row in comparison.itertuples():
        label = row.method.replace("prefix-adaptive ", "adaptive ").replace(
            "naive parameter-box + pooled conformal", "T57 naive")
        offset = label_offsets.get(row.method, (4, 3))
        axes[0].annotate(label, (row.median_normalized_width,
                                row.complete_suffix_coverage),
                         xytext=offset, textcoords="offset points", fontsize=7,
                         arrowprops=(dict(arrowstyle="-", color="0.45", lw=.5)
                                     if row.method in label_offsets else None))
    axes[0].set_xlabel("median normalized width")
    axes[0].set_ylabel("complete-suffix coverage")
    axes[0].set_ylim(.47, 1.035)
    axes[0].set_title("A  Coverage-preserving sharpness audit")
    finite = frontier[np.isfinite(frontier.maximum_prefix_normalized_width)]
    axes[1].plot(finite.maximum_prefix_normalized_width, finite.acceptance,
                 label="acceptance", color="#457B9D")
    axes[1].plot(finite.maximum_prefix_normalized_width,
                 finite.complete_coverage_accepted,
                 label="OOF complete coverage", color="#E76F51")
    axes[1].set_xlabel("maximum prefix-normalized width")
    axes[1].set_ylabel("fraction")
    axes[1].set_ylim(-.03, 1.03)
    axes[1].set_title("B  OOF width--coverage--acceptance")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(F47, dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = build_observation_cohort(connected=True, seed=20260723)
    development_names = [unit.name for role in ("train", "validation", "calibration")
                         for unit in base.role(role)]
    target_names = [unit.name for unit in base.role("target")]
    folds = load_or_run_folds(base, development_names, target_names, device)
    held, oof_scores, oof_bands, threshold, frontier = oof_score_and_route_tables(folds)
    frozen = freeze_target_bands(base, folds, held, target_names)
    # The only target-suffix access in this runner begins inside score_targets.
    target_detail, target_summary, target_trajectories, target_routes = score_targets(
        base, frozen, threshold)
    comparison = compare_t57(target_detail, target_summary)
    selection = pd.DataFrame([
        row for output in folds for row in output["selection_rows"]])
    fold_audit = pd.DataFrame([{
        "outer_fold": output["fold"],
        "held_units": ";".join(output["held_names"]),
        "outer_development_units": ";".join(output["outer_development"]),
        "outer_rashomon_members": output["outer_member_count"],
        "outer_member_labels": ";".join(output["outer_member_labels"]),
        "held_units_excluded_from_base_selection_and_meta": True,
    } for output in folds])
    provenance = pd.DataFrame([{
        "status": PROVENANCE, "unlock_status": "post-unlock",
        "outer_folds": 5, "nested_folds": 3,
        "development_physical_units": 19, "target_physical_units": 6,
        "prefix_fraction": PREFIX_FRACTION, "alpha": ALPHA,
        "rashomon_relative_tolerance": RASHOMON_RELATIVE_TOLERANCE,
        "target_diagnostic_radius_0.385_used": False,
        "target_suffix_used_for_fit_selection_calibration_or_route": False,
        "target_suffix_used_for_scoring_only": True,
        "latent_truth_used": False, "seed": SEED,
        "calibration_unit": "physical reaction--diffusion trajectory",
    }])
    with pd.ExcelWriter(T59) as writer:
        fold_audit.to_excel(writer, sheet_name="outer_fold_audit", index=False)
        selection.to_excel(writer, sheet_name="nested_selection", index=False)
        oof_scores.to_excel(writer, sheet_name="OOF_scores", index=False)
        oof_bands.to_excel(writer, sheet_name="OOF_bands", index=False)
        target_detail.to_excel(writer, sheet_name="target_sets", index=False)
        target_summary.to_excel(writer, sheet_name="target_summary", index=False)
        target_trajectories.to_excel(writer, sheet_name="target_trajectories", index=False)
        provenance.to_excel(writer, sheet_name="provenance", index=False)
    with pd.ExcelWriter(T60) as writer:
        frontier.to_excel(writer, sheet_name="OOF_router_frontier", index=False)
        target_routes.to_excel(writer, sheet_name="target_routes", index=False)
        comparison.to_excel(writer, sheet_name="T57_T59_comparison", index=False)
        pd.DataFrame([{
            "OOF_selected_maximum_prefix_normalized_width": threshold,
            "selection_coverage_requirement": 0.90,
            "selection_acceptance_requirement": 0.50,
            "target_suffix_used": False,
        }]).to_excel(writer, sheet_name="selected_route", index=False)
        provenance.to_excel(writer, sheet_name="provenance", index=False)
    plot_results(oof_scores, target_detail, target_trajectories, comparison, frontier)
    print(target_summary.to_string(index=False))
    print(target_routes.to_string(index=False))
    print(comparison.to_string(index=False))
    print("OOF selected threshold:", threshold)
    for path in (T59, T60, F46, F47):
        print("saved:", path)


if __name__ == "__main__":
    main()
