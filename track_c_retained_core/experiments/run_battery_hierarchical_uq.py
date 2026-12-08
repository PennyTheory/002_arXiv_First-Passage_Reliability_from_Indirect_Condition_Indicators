"""Prefix-scaled trajectory conformal and prefix-only rejection (T33)."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from data.battery_external import HAIRLAB_SPLITS, MIT_SPLITS
from data.battery_generalization import (
    get_hairlab_diagnostic_dataset, get_mit_diagnostic_dataset,
)
from drift.battery_hierarchical import (
    CellBalancedRateEnsemble, scale_cells, source_state_factor,
)


ALPHA = 0.05
FAMILY_SPECS = {
    "HAIRLAB": (HAIRLAB_SPLITS, get_hairlab_diagnostic_dataset, 8, 0.10),
    "MIT-Severson": (MIT_SPLITS, get_mit_diagnostic_dataset, 4, 1.00),
}


def _finite_quantile(values, alpha=ALPHA):
    values = np.sort(np.asarray(values, float))
    rank = int(math.ceil((len(values) + 1) * (1.0 - float(alpha))))
    return (float(values[rank - 1]) if rank <= len(values) else np.inf), rank


def _prefix_scale(cell, prediction):
    last = max(prediction["anchors"])
    suffix = prediction["mean"][last + 1:]
    predicted_span = max(float(np.ptp(suffix)), 1e-6)
    prefix_span = max(float(cell["W"][last] - cell["W"][0]), 1e-6)
    horizon_ratio = (len(cell["W"]) - last - 1) / max(last, 1)
    prefix_extrapolation = prefix_span * horizon_ratio
    epistemic = 2.0 * float(np.max(np.sqrt(
        prediction["variance"][last + 1:])))
    return max(predicted_span, prefix_extrapolation, epistemic, 1.0)


def _r2(truth, estimate):
    denominator = float(np.sum((truth - truth.mean()) ** 2))
    return 1.0 - float(np.sum((truth - estimate) ** 2)) / max(denominator, 1e-12)


def _family(family, splits, loader, leaf, prior_strength):
    raw = {role: [loader(name) for name in names]
           for role, names in splits.items()}
    factor = source_state_factor(raw["source"])
    data = {role: scale_cells(cells, factor) for role, cells in raw.items()}
    model = CellBalancedRateEnsemble(
        n_members=10, n_estimators=160, min_samples_leaf=leaf,
        seed=61, prior_strength=prior_strength).fit(data["source"])
    predictions = {
        role: [(cell, model.predict(cell)) for cell in data[role]]
        for role in ("calibration", "target")
    }

    absolute_scores, scaled_scores, calibration_scales = [], [], []
    for cell, prediction in predictions["calibration"]:
        last = max(prediction["anchors"])
        error = np.abs(cell["W"][last + 1:] - prediction["mean"][last + 1:])
        absolute_scores.append(float(np.max(error)))
        scaled_scores.append(float(np.max(error)) / _prefix_scale(cell, prediction))
        calibration_scales.append(float(np.mean(prediction["scales"])))
    absolute_q, absolute_rank = _finite_quantile(absolute_scores)
    scaled_q, scaled_rank = _finite_quantile(scaled_scores)

    log_scales = np.log(np.asarray(calibration_scales))
    center = float(np.median(log_scales))
    calibration_deviation = np.abs(log_scales - center)
    rows = []
    for cell, prediction in predictions["target"]:
        last = max(prediction["anchors"])
        truth = np.asarray(cell["W"])[last + 1:]
        estimate = prediction["mean"][last + 1:]
        error = np.abs(truth - estimate)
        span = max(float(np.ptp(truth)), 1e-8)
        scale = _prefix_scale(cell, prediction)
        target_random_scale = float(np.mean(prediction["scales"]))
        deviation = abs(np.log(target_random_scale) - center)
        p_value = (1.0 + float(np.sum(calibration_deviation >= deviation))) / (
            len(calibration_deviation) + 1.0)
        common = {
            "family": family, "target": cell["cond"],
            "n_calibration_cells": len(absolute_scores), "alpha": ALPHA,
            "R2": _r2(truth, estimate),
            "prefix_random_scale": target_random_scale,
            "prefix_scale_outlier_p": p_value,
            "accepted_at_0.05": p_value > 0.05,
        }
        rows.append({
            **common, "interval": "absolute trajectory-max",
            "order_statistic_rank": absolute_rank,
            "quantile": absolute_q,
            "complete_trajectory_coverage": bool(np.all(error <= absolute_q)),
            "normalized_width": 2.0 * absolute_q / span,
        })
        rows.append({
            **common, "interval": "prefix-scaled trajectory-max",
            "order_statistic_rank": scaled_rank,
            "quantile": scaled_q,
            "complete_trajectory_coverage": bool(np.all(error <= scaled_q * scale)),
            "normalized_width": 2.0 * scaled_q * scale / span,
        })
    return rows


def main():
    rows = []
    for family, spec in FAMILY_SPECS.items():
        rows.extend(_family(family, *spec))
    frame = pd.DataFrame(rows)
    interval_summary = (frame.groupby(["family", "interval"], as_index=False)
                        .agg(n_targets=("target", "size"),
                             complete_coverage=("complete_trajectory_coverage", "mean"),
                             mean_normalized_width=("normalized_width", "mean"),
                             median_normalized_width=("normalized_width", "median"),
                             n_calibration=("n_calibration_cells", "first"),
                             rank=("order_statistic_rank", "first")))
    unique = frame[frame["interval"] == "prefix-scaled trajectory-max"]
    selective_rows = []
    for family, group in unique.groupby("family"):
        accepted = group[group["accepted_at_0.05"]]
        selective_rows.append({
            "family": family, "n_targets": len(group),
            "n_accepted": len(accepted),
            "selection_coverage": len(accepted) / len(group),
            "unconditional_mean_R2": float(group["R2"].mean()),
            "selective_mean_R2": float(accepted["R2"].mean()),
            "rejected_targets": ", ".join(
                group.loc[~group["accepted_at_0.05"], "target"]),
            "rejection_rule": "rank test of prefix random-scale deviation",
        })
    selective = pd.DataFrame(selective_rows)
    output = os.path.join(C.TAB_DIR, "T33_battery_hierarchical_uq.xlsx")
    with pd.ExcelWriter(output) as writer:
        frame.to_excel(writer, sheet_name="target_intervals", index=False)
        interval_summary.to_excel(writer, sheet_name="interval_summary", index=False)
        selective.to_excel(writer, sheet_name="prefix_selective_risk", index=False)
    print(interval_summary.to_string(index=False), flush=True)
    print(selective.to_string(index=False), flush=True)
    print("saved:", output, flush=True)


if __name__ == "__main__":
    main()
