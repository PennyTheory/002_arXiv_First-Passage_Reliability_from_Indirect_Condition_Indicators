"""Post-unlock NASA shape-only transfer and prefix representation-support audit."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from data.battery_external import MIT_SPLITS, RESAMPLE_POINTS
from data.battery_generalization import get_mit_diagnostic_dataset
from data.battery_nasa_pcoe import NASA_TARGETS, get_nasa_pcoe_dataset
from drift.battery_hierarchical import CellBalancedRateEnsemble, early_prefix_indices
from drift.battery_sequence import PositiveRateGRUBaseline
from experiments.run_nasa_pcoe_prospective_confirmatory import (
    GRU_SEEDS, TREE_SEEDS, TREE_WEIGHT, _gru_ensemble_prediction, _metrics,
    _percentage_cell, _tree_ensemble_prediction,
)


CHUNK = 2 * RESAMPLE_POINTS + 4
N_CHANNEL_PHASES = 6


def _shape_only(cell):
    item = dict(cell)
    values = np.asarray(cell["X_minimal"], float)
    indices = np.concatenate([
        np.arange(chunk * CHUNK + RESAMPLE_POINTS,
                  chunk * CHUNK + 2 * RESAMPLE_POINTS)
        for chunk in range(N_CHANNEL_PHASES)])
    item["X_shape"] = values[:, indices]
    if item["X_shape"].shape[1] != 96:
        raise ValueError(f"{cell['cond']}: invalid shape-only feature count")
    return item


def _support_rows(source, calibration, targets):
    rows = []
    for feature_key in ("X_minimal", "X_shape"):
        scaler = StandardScaler().fit(np.concatenate(
            [cell[feature_key] for cell in source]))

        def score(cell):
            last = max(early_prefix_indices(len(cell["W"])))
            z = scaler.transform(cell[feature_key][:last + 1])
            return float(np.max(np.sqrt(np.mean(z ** 2, axis=1))))

        calibration_scores = np.asarray([score(cell) for cell in calibration])
        for cell in targets:
            value = score(cell)
            p_value = (1.0 + float(np.sum(calibration_scores >= value))) / (
                len(calibration_scores) + 1.0)
            rows.append({
                "target": cell["cond"], "condition": cell["condition"],
                "feature_set": feature_key, "prefix_support_score": value,
                "calibration_max_score": float(np.max(calibration_scores)),
                "rank_p_value": p_value, "accepted_at_0.05": p_value > 0.05,
                "n_calibration_cells": len(calibration_scores),
                "suffix_outcome_used": False,
            })
    return pd.DataFrame(rows)


def _evaluate_shape(source, validation, targets):
    tree_models = [CellBalancedRateEnsemble(
        n_members=1, n_estimators=160, min_samples_leaf=4,
        max_features=0.7, seed=seed, prior_strength=1.0).fit(
            source, feature_key="X_shape") for seed in TREE_SEEDS]
    gru_models = [PositiveRateGRUBaseline(
        seed=seed, prior_strength=1.0).fit(
            source, validation, feature_key="X_shape") for seed in GRU_SEEDS]
    rows, points = [], []
    for cell in targets:
        tree = _tree_ensemble_prediction(tree_models, cell)
        gru = _gru_ensemble_prediction(gru_models, cell)
        last = max(tree["anchors"])
        methods = {
            "Shape-only hierarchical ensemble": tree["mean"],
            "Shape-only positive-rate GRU": gru["mean"],
            "Shape-only fixed fusion": (TREE_WEIGHT * tree["mean"] +
                                         (1.0 - TREE_WEIGHT) * gru["mean"]),
        }
        for method, estimate in methods.items():
            row = {"target": cell["cond"], "condition": cell["condition"],
                   "method": method, "feature_set": "X_shape"}
            row.update(_metrics(cell, estimate, tree["anchors"]))
            rows.append(row)
            for cycle, truth, prediction in zip(
                    cell["cycle_index"][last + 1:], cell["W"][last + 1:],
                    estimate[last + 1:]):
                points.append({
                    "target": cell["cond"], "condition": cell["condition"],
                    "method": method, "cycle_index": int(cycle),
                    "truth": float(truth), "estimate": float(prediction),
                })
    cells = pd.DataFrame(rows)
    summary = (cells.groupby("method", as_index=False)
               .agg(n_cells=("target", "size"), mean_R2=("R2", "mean"),
                    median_R2=("R2", "median"),
                    mean_normalized_RMSE=("normalized_RMSE", "mean"),
                    mean_MAE=("MAE", "mean")))
    return cells, pd.DataFrame(points), summary


def main():
    raw = {role: [get_mit_diagnostic_dataset(name) for name in names]
           for role, names in MIT_SPLITS.items()}
    mit = {role: [_shape_only(_percentage_cell(cell)) for cell in cells]
           for role, cells in raw.items()}
    targets = [_shape_only(get_nasa_pcoe_dataset(name)) for name in NASA_TARGETS]
    support = _support_rows(mit["source"], mit["calibration"], targets)
    cells, points, summary = _evaluate_shape(
        mit["source"], mit["validation"], targets)
    support_summary = (support.groupby("feature_set", as_index=False)
                       .agg(n_targets=("target", "size"),
                            n_accepted=("accepted_at_0.05", "sum"),
                            median_target_score=("prefix_support_score", "median"),
                            calibration_max_score=("calibration_max_score", "first")))
    output = os.path.join(C.TAB_DIR, "T40_nasa_pcoe_postunlock_shape.xlsx")
    with pd.ExcelWriter(output) as writer:
        support_summary.to_excel(writer, sheet_name="support_summary", index=False)
        support.to_excel(writer, sheet_name="prefix_support", index=False)
        summary.to_excel(writer, sheet_name="equal_cell_summary", index=False)
        cells.to_excel(writer, sheet_name="cell_metrics", index=False)
        points.to_excel(writer, sheet_name="point_predictions", index=False)
    print(support_summary.to_string(index=False), flush=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
