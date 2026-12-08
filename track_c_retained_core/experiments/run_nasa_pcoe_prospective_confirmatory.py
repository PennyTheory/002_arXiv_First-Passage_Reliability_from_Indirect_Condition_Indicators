"""One-shot NASA PCoE prospective performance-lock evaluation (T37-T39)."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from data.battery_external import MIT_SPLITS
from data.battery_generalization import get_mit_diagnostic_dataset
from data.battery_nasa_pcoe import (
    MANIFEST_SHA256, NASA_CACHE, NASA_TARGETS, PROTOCOL_SHA256,
    get_nasa_pcoe_dataset,
)
from drift.battery_hierarchical import CellBalancedRateEnsemble, early_prefix_indices
from drift.battery_sequence import PositiveRateGRUBaseline
from experiments.run_battery_hierarchical_uq import _prefix_scale


TREE_SEEDS = tuple(range(61, 71))
GRU_SEEDS = (61, 62, 63)
TREE_WEIGHT = 0.50
ALPHA = 0.05
BOOTSTRAP_REPLICATES = 10_000
METHOD_TREE = "Hierarchical rate ensemble"
METHOD_GRU = "Positive-rate GRU ensemble"
METHOD_FUSION = "Locked tree/GRU fusion"
METHOD_HOLD = "Hold-last"
METHOD_RECENT = "Recent positive prefix rate"
T37_PATH = os.path.join(C.TAB_DIR, "T37_nasa_pcoe_lock_audit.xlsx")
T38_PATH = os.path.join(C.TAB_DIR, "T38_nasa_pcoe_confirmatory.xlsx")
T39_PATH = os.path.join(C.TAB_DIR, "T39_nasa_pcoe_uq.xlsx")


def _percentage_cell(cell):
    item = dict(cell)
    capacity0 = float(np.asarray(cell["capacity"], float)[0])
    if not np.isfinite(capacity0) or capacity0 <= 0:
        raise ValueError(f"{cell['cond']}: invalid first retained capacity")
    factor = 100.0 / capacity0
    item["W"] = np.asarray(cell["W"], float) * factor
    item["delta"] = np.r_[0.0, np.diff(item["W"])]
    gaps = np.asarray(item["cycle_gap"], float)
    item["rate_per_cycle"] = item["delta"] / gaps
    item["W0"] = float(item["W"][0])
    return item


def _tree_ensemble_prediction(models, cell):
    predictions = [model.predict(cell) for model in models]
    members = np.vstack([prediction["mean"] for prediction in predictions])
    return {
        "mean": members.mean(axis=0),
        "variance": members.var(axis=0, ddof=1),
        "members": members,
        "scales": np.asarray([
            float(prediction["scales"][0]) for prediction in predictions]),
        "anchors": predictions[0]["anchors"],
    }


def _gru_ensemble_prediction(models, cell):
    predictions = [model.predict(cell) for model in models]
    members = np.vstack([prediction["mean"] for prediction in predictions])
    return {
        "mean": members.mean(axis=0), "members": members,
        "scales": np.asarray([float(prediction["scale"])
                              for prediction in predictions]),
        "anchors": predictions[0]["anchors"],
    }


def _hold_last(cell, anchors):
    last = max(anchors)
    estimate = np.asarray(cell["W"], float).copy()
    estimate[last + 1:] = estimate[last]
    return estimate


def _recent_positive_rate(cell, anchors, recent_intervals=3):
    state = np.asarray(cell["W"], float)
    cycle = np.asarray(cell["cycle_index"], float)
    known = np.asarray([0] + sorted(set(int(index) for index in anchors)), int)
    slopes = np.diff(state[known]) / np.diff(cycle[known])
    count = min(int(recent_intervals), len(slopes))
    rate = max(0.0, float(np.median(slopes[-count:])))
    last = known[-1]
    estimate = state.copy()
    estimate[last + 1:] = state[last] + rate * (cycle[last + 1:] - cycle[last])
    return np.maximum.accumulate(estimate)


def _metrics(cell, estimate, anchors):
    last = max(anchors)
    truth = np.asarray(cell["W"], float)[last + 1:]
    estimate = np.asarray(estimate, float)[last + 1:]
    residual = estimate - truth
    span = max(float(np.ptp(truth)), 1e-8)
    denominator = float(np.sum((truth - truth.mean()) ** 2))
    weights = np.linspace(1.0, 2.0, len(truth))
    weights /= weights.sum()
    return {
        "R2": (1.0 - float(residual @ residual) / denominator
               if denominator > 1e-12 else np.nan),
        "MAE": float(np.mean(np.abs(residual))),
        "RMSE": float(np.sqrt(np.mean(residual ** 2))),
        "relative_MAE": float(np.mean(np.abs(residual))) / span,
        "normalized_RMSE": float(np.sqrt(np.mean(residual ** 2))) / span,
        "life_weighted_RMSE": float(np.sqrt(np.sum(weights * residual ** 2))),
        "endpoint_absolute_error": float(abs(residual[-1])),
        "suffix_span": span, "n_suffix": len(truth),
    }


def _cell_and_point_rows(cells, predictions):
    cell_rows, point_rows = [], []
    for cell in cells:
        methods = predictions[cell["cond"]]
        anchors = methods["anchors"]
        last = max(anchors)
        for method in (METHOD_TREE, METHOD_GRU, METHOD_FUSION,
                       METHOD_HOLD, METHOD_RECENT):
            row = {
                "family": "NASA-PCoE", "target": cell["cond"],
                "condition": cell["condition"], "method": method,
                "n_anchors": len(anchors), "last_anchor_index": last,
                "last_anchor_cycle": int(cell["cycle_index"][last]),
                "eol_observed": bool(cell["eol_observed"]),
                "eol_cycle_index": int(cell["eol_cycle_index"]),
            }
            row.update(_metrics(cell, methods[method], anchors))
            cell_rows.append(row)
            for cycle, truth, estimate in zip(
                    cell["cycle_index"][last + 1:], cell["W"][last + 1:],
                    methods[method][last + 1:]):
                point_rows.append({
                    "family": "NASA-PCoE", "target": cell["cond"],
                    "condition": cell["condition"], "method": method,
                    "cycle_index": int(cycle), "truth": float(truth),
                    "estimate": float(estimate),
                })
    return pd.DataFrame(cell_rows), pd.DataFrame(point_rows)


def _summaries(cells, points):
    summary = (cells.groupby("method", as_index=False)
               .agg(n_cells=("target", "size"), n_finite_R2=("R2", "count"),
                    mean_R2=("R2", "mean"), median_R2=("R2", "median"),
                    mean_MAE=("MAE", "mean"), mean_RMSE=("RMSE", "mean"),
                    mean_relative_MAE=("relative_MAE", "mean"),
                    mean_normalized_RMSE=("normalized_RMSE", "mean"),
                    mean_life_weighted_RMSE=("life_weighted_RMSE", "mean"),
                    mean_endpoint_error=("endpoint_absolute_error", "mean")))
    condition = (cells.groupby(["condition", "method"], as_index=False)
                 .agg(n_cells=("target", "size"), mean_R2=("R2", "mean"),
                      mean_normalized_RMSE=("normalized_RMSE", "mean"),
                      mean_MAE=("MAE", "mean")))
    pooled = []
    for method, group in points.groupby("method"):
        truth = group["truth"].to_numpy(float)
        estimate = group["estimate"].to_numpy(float)
        residual = estimate - truth
        denominator = float(np.sum((truth - truth.mean()) ** 2))
        pooled.append({
            "method": method, "n_suffix_observations": len(group),
            "pooled_R2": 1.0 - float(residual @ residual) / denominator,
            "pooled_RMSE": float(np.sqrt(np.mean(residual ** 2))),
            "pooled_normalized_RMSE": float(np.sqrt(np.mean(residual ** 2))) /
            max(float(np.ptp(truth)), 1e-8),
        })
    return summary, condition, pd.DataFrame(pooled)


def _bootstrap(cells):
    rng = np.random.default_rng(20260722)
    rows = []
    for method, group in cells.groupby("method"):
        values = group[["R2", "normalized_RMSE", "MAE"]].to_numpy(float)
        draws = rng.integers(0, len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
        for column, metric in enumerate(("mean_R2", "mean_normalized_RMSE",
                                         "mean_MAE")):
            sampled = np.nanmean(values[draws, column], axis=1)
            rows.append({
                "method": method, "estimand": metric,
                "estimate": float(np.nanmean(values[:, column])),
                "lower_95": float(np.nanquantile(sampled, 0.025)),
                "upper_95": float(np.nanquantile(sampled, 0.975)),
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "resampling_unit": "physical cell",
            })
    return pd.DataFrame(rows)


def _success_rule(cells, pooled):
    fusion = cells[cells["method"] == METHOD_FUSION].sort_values("target")
    recent = cells[cells["method"] == METHOD_RECENT].sort_values("target")
    if fusion["target"].tolist() != recent["target"].tolist():
        raise ValueError("Primary and recent-rate target rows are not aligned")
    difference = (recent["normalized_RMSE"].to_numpy(float) -
                  fusion["normalized_RMSE"].to_numpy(float))
    wins = int(np.sum(difference > 0))
    sign_p = float(binomtest(wins, len(difference), 0.5,
                             alternative="greater").pvalue)
    wilcoxon_p = float(wilcoxon(
        difference, alternative="greater", zero_method="wilcox").pvalue)
    mean_r2 = float(fusion["R2"].mean())
    pooled_r2 = float(pooled.loc[
        pooled["method"] == METHOD_FUSION, "pooled_R2"].iloc[0])
    checks = {
        "fusion_equal_cell_mean_R2_gt_0": mean_r2 > 0,
        "fusion_pooled_R2_gt_0": pooled_r2 > 0,
        "fusion_NRMSE_wins_at_least_19_of_28": wins >= 19,
        "paired_one_sided_wilcoxon_p_lt_0.05": wilcoxon_p < 0.05,
    }
    return pd.DataFrame([{
        "protocol_sha256": PROTOCOL_SHA256,
        "primary_method": METHOD_FUSION, "comparator": METHOD_RECENT,
        "n_cells": len(difference), "NRMSE_wins": wins,
        "one_sided_sign_p": sign_p, "one_sided_wilcoxon_p": wilcoxon_p,
        "fusion_equal_cell_mean_R2": mean_r2, "fusion_pooled_R2": pooled_r2,
        **checks, "confirmatory_success": all(checks.values()),
    }])


def _finite_quantile(values, alpha=ALPHA):
    values = np.sort(np.asarray(values, float))
    rank = int(math.ceil((len(values) + 1) * (1.0 - float(alpha))))
    return (float(values[rank - 1]) if rank <= len(values) else np.inf), rank


def _uq_rows(calibration, targets, tree_models, target_predictions):
    errors, scaled_errors, calibration_scales = [], [], []
    calibration_predictions = {}
    for cell in calibration:
        prediction = _tree_ensemble_prediction(tree_models, cell)
        calibration_predictions[cell["cond"]] = prediction
        last = max(prediction["anchors"])
        error = np.abs(cell["W"][last + 1:] - prediction["mean"][last + 1:])
        errors.append(float(np.max(error)))
        scaled_errors.append(float(np.max(error)) / _prefix_scale(cell, prediction))
        calibration_scales.append(float(np.mean(prediction["scales"])))
    absolute_q, absolute_rank = _finite_quantile(errors)
    scaled_q, scaled_rank = _finite_quantile(scaled_errors)
    log_scales = np.log(np.asarray(calibration_scales))
    center = float(np.median(log_scales))
    deviations = np.abs(log_scales - center)
    rows = []
    for cell in targets:
        prediction = target_predictions[cell["cond"]]
        last = max(prediction["anchors"])
        truth = cell["W"][last + 1:]
        estimate = prediction["mean"][last + 1:]
        error = np.abs(truth - estimate)
        span = max(float(np.ptp(truth)), 1e-8)
        target_scale = float(np.mean(prediction["scales"]))
        deviation = abs(np.log(target_scale) - center)
        p_value = (1.0 + float(np.sum(deviations >= deviation))) / (
            len(deviations) + 1.0)
        prefix_scale = _prefix_scale(cell, prediction)
        common = {
            "family": "NASA-PCoE", "target": cell["cond"],
            "condition": cell["condition"], "n_calibration_cells": len(errors),
            "alpha": ALPHA, "prefix_random_scale": target_scale,
            "prefix_scale_outlier_p": p_value,
            "accepted_at_0.05": p_value > 0.05,
            "cross_dataset_exchangeability_claimed": False,
        }
        rows.append({
            **common, "interval": "absolute trajectory-max",
            "order_statistic_rank": absolute_rank, "quantile": absolute_q,
            "complete_trajectory_coverage": bool(np.all(error <= absolute_q)),
            "normalized_width": 2.0 * absolute_q / span,
        })
        rows.append({
            **common, "interval": "prefix-scaled trajectory-max",
            "order_statistic_rank": scaled_rank, "quantile": scaled_q,
            "complete_trajectory_coverage": bool(
                np.all(error <= scaled_q * prefix_scale)),
            "normalized_width": 2.0 * scaled_q * prefix_scale / span,
        })
    return pd.DataFrame(rows)


def _semantic_audit(targets):
    return pd.DataFrame([{
        "target": cell["cond"], "condition": cell["condition"],
        "n_diagnostics": len(cell["W"]), "n_features": cell["X_minimal"].shape[1],
        "first_cycle": int(cell["cycle_index"][0]),
        "last_cycle": int(cell["cycle_index"][-1]),
        "minimum_cycle_gap": int(np.min(cell["cycle_gap"][1:])),
        "raw_reference_records": int(cell["raw_reference_records"]),
        "invalid_reference_records": int(cell["invalid_reference_records"]),
        "technical_replicates_collapsed": int(
            cell["technical_replicates_collapsed"]),
        "all_features_strictly_precede_labels": bool(np.all(
            cell["feature_last_step_position"] < cell["label_first_step_position"])),
        "capacity_or_reference_trace_used_as_input": False,
        "eol_observed": bool(cell["eol_observed"]),
        "eol_cycle_index": int(cell["eol_cycle_index"]),
    } for cell in targets])


def main():
    existing = [path for path in (T37_PATH, T38_PATH, T39_PATH)
                if os.path.exists(path)]
    if existing:
        raise RuntimeError(
            "Locked NASA outputs already exist and cannot be overwritten: " +
            ", ".join(existing))
    raw = {role: [get_mit_diagnostic_dataset(name) for name in names]
           for role, names in MIT_SPLITS.items()}
    mit = {role: [_percentage_cell(cell) for cell in cells]
           for role, cells in raw.items()}
    targets = [get_nasa_pcoe_dataset(name) for name in NASA_TARGETS]

    tree_models = [CellBalancedRateEnsemble(
        n_members=1, n_estimators=160, min_samples_leaf=4,
        max_features=0.7, seed=seed, prior_strength=1.0).fit(mit["source"])
        for seed in TREE_SEEDS]
    tree_target = {cell["cond"]: _tree_ensemble_prediction(tree_models, cell)
                   for cell in targets}

    gru_models, gru_audit = [], []
    for seed in GRU_SEEDS:
        model = PositiveRateGRUBaseline(seed=seed, prior_strength=1.0).fit(
            mit["source"], mit["validation"])
        gru_models.append(model)
        gru_audit.append({
            "seed": seed, "validation_loss": model.validation_loss,
            "epochs_completed": model.epochs_completed,
        })

    predictions = {}
    for cell in targets:
        tree = tree_target[cell["cond"]]
        gru = _gru_ensemble_prediction(gru_models, cell)
        if tree["anchors"] != gru["anchors"]:
            raise ValueError(f"{cell['cond']}: tree/GRU anchor mismatch")
        anchors = tree["anchors"]
        predictions[cell["cond"]] = {
            "anchors": anchors, METHOD_TREE: tree["mean"], METHOD_GRU: gru["mean"],
            METHOD_FUSION: TREE_WEIGHT * tree["mean"] +
            (1.0 - TREE_WEIGHT) * gru["mean"],
            METHOD_HOLD: _hold_last(cell, anchors),
            METHOD_RECENT: _recent_positive_rate(cell, anchors),
        }

    cell_rows, point_rows = _cell_and_point_rows(targets, predictions)
    summary, condition, pooled = _summaries(cell_rows, point_rows)
    bootstrap = _bootstrap(cell_rows)
    success = _success_rule(cell_rows, pooled)
    audit = _semantic_audit(targets)
    metadata = pd.DataFrame([{
        "protocol_sha256": PROTOCOL_SHA256, "manifest_sha256": MANIFEST_SHA256,
        "cache": str(NASA_CACHE), "n_targets": len(targets),
        "n_conditions": audit["condition"].nunique(),
        "n_eol_observed": int(audit["eol_observed"].sum()),
        "n_right_censored": int((~audit["eol_observed"]).sum()),
        "tree_seeds": ",".join(map(str, TREE_SEEDS)),
        "gru_seeds": ",".join(map(str, GRU_SEEDS)),
        "tree_weight": TREE_WEIGHT, "nasa_used_for_model_selection": False,
    }])

    with pd.ExcelWriter(T37_PATH) as writer:
        metadata.to_excel(writer, sheet_name="lock_metadata", index=False)
        audit.to_excel(writer, sheet_name="cell_semantics", index=False)
        (audit.groupby("condition", as_index=False)
         .agg(n_cells=("target", "size"), min_diagnostics=("n_diagnostics", "min"),
              max_diagnostics=("n_diagnostics", "max"),
              n_eol_observed=("eol_observed", "sum"),
              all_inputs_precede_labels=(
                  "all_features_strictly_precede_labels", "all"))
         .to_excel(writer, sheet_name="condition_semantics", index=False))

    with pd.ExcelWriter(T38_PATH) as writer:
        success.to_excel(writer, sheet_name="confirmatory_decision", index=False)
        summary.to_excel(writer, sheet_name="equal_cell_summary", index=False)
        pooled.to_excel(writer, sheet_name="pooled_summary", index=False)
        condition.to_excel(writer, sheet_name="condition_summary", index=False)
        bootstrap.to_excel(writer, sheet_name="cell_bootstrap", index=False)
        cell_rows.to_excel(writer, sheet_name="cell_metrics", index=False)
        point_rows.to_excel(writer, sheet_name="point_predictions", index=False)
        pd.DataFrame(gru_audit).to_excel(
            writer, sheet_name="gru_training_audit", index=False)

    uq = _uq_rows(mit["calibration"], targets, tree_models, tree_target)
    uq_summary = (uq.groupby("interval", as_index=False)
                  .agg(n_targets=("target", "size"),
                       empirical_complete_coverage=(
                           "complete_trajectory_coverage", "mean"),
                       mean_normalized_width=("normalized_width", "mean"),
                       median_normalized_width=("normalized_width", "median"),
                       n_accepted=("accepted_at_0.05", "sum"),
                       n_calibration=("n_calibration_cells", "first"),
                       order_statistic_rank=("order_statistic_rank", "first")))
    with pd.ExcelWriter(T39_PATH) as writer:
        uq.to_excel(writer, sheet_name="target_intervals", index=False)
        uq_summary.to_excel(writer, sheet_name="interval_summary", index=False)

    print(success.to_string(index=False), flush=True)
    print(summary.to_string(index=False), flush=True)
    print(pooled.to_string(index=False), flush=True)
    print(uq_summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
