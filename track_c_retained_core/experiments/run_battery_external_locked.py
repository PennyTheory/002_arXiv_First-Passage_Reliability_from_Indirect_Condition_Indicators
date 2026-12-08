"""Locked cell-level evaluation on HAIRLAB and MIT Severson cohorts."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.ensemble import ExtraTreesRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from data.battery_external import (
    HAIRLAB_CALIBRATION, HAIRLAB_SOURCE, HAIRLAB_TARGET, HAIRLAB_VALIDATION,
    MIT_CALIBRATION, MIT_SOURCE, MIT_TARGET, MIT_VALIDATION,
    get_hairlab_dataset, get_mit_dataset,
)
from drift import tracker
from drift.causal import (causal_anchor_controls, prefix_anchor_indices,
                          scale_bundle, source_unit_scale, suffix_mask)
from drift.metrics import mae, r2, rmse
from drift.safe_selector import absolute_time_rate, select_rate


SEEDS = list(range(61, 71))
NEAR_OPTIMAL_GRID = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
METHOD = "Locked safe mechanism transport"
ALPHA = 0.05


def _fit_models(sources, seed):
    models = []
    for source_index, source in enumerate(sources):
        model = ExtraTreesRegressor(
            n_estimators=160, min_samples_leaf=2, max_features=0.7,
            random_state=int(seed) + source_index, n_jobs=-1,
        ).fit(source["X"], source["delta"])
        models.append((source, model))
    return models


def _candidates(models, target):
    candidates = []
    for source, model in models:
        tree_rate = np.maximum(model.predict(target["X"]), 0.0)
        tree_rate[0] = 0.0
        candidates.append((f"{source['cond']}: tree", source["cond"],
                           "covariate tree", tree_rate))
        candidates.append((f"{source['cond']}: absolute-time template",
                           source["cond"], "absolute-time template",
                           absolute_time_rate(source, len(target["W"]))))
    return candidates


def _integrate(rate, target, anchors):
    anchor_values = {int(i): float(target["W"][i]) for i in anchors}
    calibrated, _ = tracker.calibrate_rate_scale(
        rate, anchor_values, float(target["W"][0]))
    estimate, _ = tracker.integrate(
        calibrated, np.full(len(calibrated), 1e-9), float(target["W"][0]),
        anchors=anchor_values, meas_noise=1e-5)
    return estimate


def _metrics(target, estimate, mask):
    truth = np.asarray(target["W"], float)[mask]
    estimate = np.asarray(estimate, float)[mask]
    span = max(float(np.ptp(truth)), 1e-8)
    return {
        "R2": r2(truth, estimate), "MAE": mae(truth, estimate),
        "RMSE": rmse(truth, estimate),
        "normalized_RMSE": rmse(truth, estimate) / span,
        "endpoint_absolute_error": abs(float(estimate[-1] - truth[-1])),
        "suffix_span": span, "n_suffix": int(mask.sum()),
    }


def _finite_quantile(scores, alpha=ALPHA):
    scores = np.sort(np.asarray(scores, float))
    rank = int(math.ceil((len(scores) + 1) * (1.0 - float(alpha))))
    if rank > len(scores):
        return float("inf"), rank
    return float(scores[rank - 1]), rank


def _bootstrap_mean_ci(values, seed=20260722, repetitions=10000):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(values, size=(repetitions, len(values)), replace=True), axis=1)
    return tuple(float(v) for v in np.quantile(means, [0.025, 0.975]))


def _family_spec():
    return {
        "HAIRLAB-locked": {
            "loader": get_hairlab_dataset, "source": HAIRLAB_SOURCE,
            "validation": HAIRLAB_VALIDATION, "calibration": HAIRLAB_CALIBRATION,
            "target": HAIRLAB_TARGET, "exchangeability": False,
        },
        "MIT-Severson-locked": {
            "loader": get_mit_dataset, "source": MIT_SOURCE,
            "validation": MIT_VALIDATION, "calibration": MIT_CALIBRATION,
            "target": MIT_TARGET, "exchangeability": True,
        },
    }


def _evaluate_family(family, spec):
    loader = spec["loader"]
    raw = {role: [loader(name) for name in spec[role]]
           for role in ("source", "validation", "calibration", "target")}
    factor = source_unit_scale(raw["source"])
    data = {role: [scale_bundle(bundle, factor) for bundle in bundles]
            for role, bundles in raw.items()}
    rows, selections, candidate_rows, conformal_rows = [], [], [], []

    for seed in SEEDS:
        print(f"[{family}] seed={seed}: fitting {len(data['source'])} source experts",
              flush=True)
        models = _fit_models(data["source"], seed)
        candidate_cache = {}

        def candidates(bundle):
            key = bundle["cond"]
            if key not in candidate_cache:
                candidate_cache[key] = _candidates(models, bundle)
            return candidate_cache[key]

        grid = []
        for epsilon in NEAR_OPTIMAL_GRID:
            errors = []
            for bundle in data["validation"]:
                anchors = prefix_anchor_indices(len(bundle["W"]), 12, 0.20)
                mask = suffix_mask(len(bundle["W"]), anchors)
                rate, _ = select_rate(candidates(bundle), data["source"], bundle,
                                      anchors, near_optimal=epsilon)
                errors.append(_metrics(bundle, _integrate(rate, bundle, anchors),
                                       mask)["normalized_RMSE"])
            grid.append((float(np.mean(errors)), epsilon))
        _, selected_epsilon = min(grid)
        selections.append({
            "family": family, "seed": seed, "selected_near_optimal": selected_epsilon,
            "source_unit_factor": factor,
            **{f"validation_nrmse_eps_{eps:g}": score for score, eps in grid},
        })

        estimates = {}
        for split in ("calibration", "target"):
            for target in data[split]:
                anchors = prefix_anchor_indices(len(target["W"]), 12, 0.20)
                mask = suffix_mask(len(target["W"]), anchors)
                rate, info = select_rate(candidates(target), data["source"], target,
                                         anchors, near_optimal=selected_epsilon)
                estimate = _integrate(rate, target, anchors)
                estimates[(split, target["cond"])] = (target, estimate, mask)
                record = {
                    "family": family, "split": split, "target": target["cond"],
                    "seed": seed, "method": METHOD,
                    "selected": info["selected"], "accepted": info["accepted"],
                    "selected_source": info["selected_source"],
                    "selected_kind": info["selected_kind"],
                    "covariate_override": info["covariate_override"],
                    "rolling_loss": info["selected_loss"],
                    "fallback_loss": info["fallback_loss"],
                    "near_optimal": selected_epsilon,
                }
                record.update(_metrics(target, estimate, mask))
                rows.append(record)
                for candidate in info["candidate_audit"]:
                    candidate_rows.append({
                        "family": family, "split": split, "target": target["cond"],
                        "seed": seed,
                        **{key: value for key, value in candidate.items() if key != "rate"},
                    })
                if split == "target":
                    for method, control in causal_anchor_controls(
                            target["W"], anchors).items():
                        control_row = {
                            "family": family, "split": split,
                            "target": target["cond"], "seed": seed, "method": method,
                        }
                        control_row.update(_metrics(target, control, mask))
                        rows.append(control_row)

        calibration_scores = []
        for target, estimate, mask in (
                estimates[("calibration", name)] for name in spec["calibration"]):
            calibration_scores.append(float(np.max(
                np.abs(np.asarray(target["W"])[mask] - np.asarray(estimate)[mask]))))
        quantile, rank = _finite_quantile(calibration_scores)
        for name in spec["target"]:
            target, estimate, mask = estimates[("target", name)]
            truth = np.asarray(target["W"])[mask]
            center = np.asarray(estimate)[mask]
            covered = np.logical_and(truth >= center - quantile, truth <= center + quantile)
            conformal_rows.append({
                "family": family, "target": name, "seed": seed,
                "n_calibration_cells": len(calibration_scores),
                "order_statistic_rank": rank, "alpha": ALPHA,
                "quantile": quantile, "point_coverage": float(np.mean(covered)),
                "complete_trajectory_coverage": bool(np.all(covered)),
                "normalized_width": 2.0 * quantile / max(float(np.ptp(truth)), 1e-8),
                "exchangeability_claimed": bool(spec["exchangeability"]),
            })
    return (pd.DataFrame(rows), pd.DataFrame(selections),
            pd.DataFrame(candidate_rows), pd.DataFrame(conformal_rows))


def _summaries(all_metrics):
    target = all_metrics[all_metrics["split"] == "target"].copy()
    by_target = (target.groupby(["family", "method", "target"])
                 .agg(R2=("R2", "mean"), normalized_RMSE=("normalized_RMSE", "mean"),
                      endpoint_error=("endpoint_absolute_error", "mean"))
                 .reset_index())
    summary_rows, test_rows = [], []
    for (family, method), frame in by_target.groupby(["family", "method"]):
        r2_ci = _bootstrap_mean_ci(frame["R2"], seed=20260722 + len(summary_rows))
        nrmse_ci = _bootstrap_mean_ci(
            frame["normalized_RMSE"], seed=20261722 + len(summary_rows))
        summary_rows.append({
            "family": family, "method": method,
            "n_independent_target_cells": len(frame),
            "R2_mean": float(frame["R2"].mean()), "R2_ci_low": r2_ci[0],
            "R2_ci_high": r2_ci[1],
            "normalized_RMSE_mean": float(frame["normalized_RMSE"].mean()),
            "normalized_RMSE_ci_low": nrmse_ci[0],
            "normalized_RMSE_ci_high": nrmse_ci[1],
            "endpoint_error_mean": float(frame["endpoint_error"].mean()),
            "inference_unit": "physical cell after averaging algorithmic seeds",
        })
    for family in by_target["family"].unique():
        model = by_target[(by_target["family"] == family) &
                          (by_target["method"] == METHOD)]
        for baseline in ("Hold-last", "Linear-time extrapolation",
                         "Recent positive-rate extrapolation", "PCHIP extrapolation"):
            control = by_target[(by_target["family"] == family) &
                                (by_target["method"] == baseline)]
            paired = model.merge(control, on=["family", "target"],
                                 suffixes=("_model", "_base"))
            delta = paired["normalized_RMSE_model"] - paired["normalized_RMSE_base"]
            non_ties = delta[delta != 0]
            wins = int((non_ties < 0).sum())
            try:
                wilcoxon_p = float(wilcoxon(delta, alternative="less").pvalue)
            except ValueError:
                wilcoxon_p = np.nan
            test_rows.append({
                "family": family, "baseline": baseline,
                "n_independent_target_cells": len(paired), "wins": wins,
                "losses": int((non_ties > 0).sum()),
                "ties": int((delta == 0).sum()),
                "mean_delta_normalized_RMSE": float(delta.mean()),
                "one_sided_sign_test_p": (float(binomtest(
                    wins, len(non_ties), 0.5, alternative="greater").pvalue)
                    if len(non_ties) else np.nan),
                "one_sided_wilcoxon_p": wilcoxon_p,
            })
    return by_target, pd.DataFrame(summary_rows), pd.DataFrame(test_rows)


def main():
    metrics, selections, candidates, conformal = [], [], [], []
    for family, spec in _family_spec().items():
        frames = _evaluate_family(family, spec)
        for target, frame in zip((metrics, selections, candidates, conformal), frames):
            target.append(frame)
    metrics = pd.concat(metrics, ignore_index=True)
    selections = pd.concat(selections, ignore_index=True)
    candidates = pd.concat(candidates, ignore_index=True)
    conformal = pd.concat(conformal, ignore_index=True)
    by_target, summary, tests = _summaries(metrics)
    conformal_summary = (conformal.groupby("family")
                         .agg(n_target_seed_rows=("target", "size"),
                              n_independent_targets=("target", "nunique"),
                              complete_coverage=("complete_trajectory_coverage", "mean"),
                              point_coverage=("point_coverage", "mean"),
                              normalized_width=("normalized_width", "mean"),
                              n_calibration=("n_calibration_cells", "first"),
                              exchangeability_claimed=("exchangeability_claimed", "first"))
                         .reset_index())
    output = os.path.join(C.TAB_DIR, "T29_locked_battery_external.xlsx")
    with pd.ExcelWriter(output) as writer:
        metrics.to_excel(writer, sheet_name="all_metrics", index=False)
        by_target.to_excel(writer, sheet_name="cell_means", index=False)
        summary.to_excel(writer, sheet_name="physical_cell_summary", index=False)
        tests.to_excel(writer, sheet_name="paired_cell_tests", index=False)
        conformal.to_excel(writer, sheet_name="trajectory_conformal", index=False)
        conformal_summary.to_excel(writer, sheet_name="conformal_summary", index=False)
        selections.to_excel(writer, sheet_name="validation_selection", index=False)
        candidates.to_excel(writer, sheet_name="candidate_audit", index=False)
    print(summary.to_string(index=False), flush=True)
    print(tests.to_string(index=False), flush=True)
    print(conformal_summary.to_string(index=False), flush=True)
    print("saved:", output, flush=True)


if __name__ == "__main__":
    main()
