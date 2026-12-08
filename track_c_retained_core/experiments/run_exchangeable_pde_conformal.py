"""Nineteen-path split conformal validation on the frozen iid PDE cohort."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from data.diffusion_reaction_parameter import get_parameter_dataset
from data.pde_exchangeable import (CALIBRATION_NAMES, TARGET_NAMES,
                                   get_exchangeable_dataset)
from drift import tracker
from drift.causal import prefix_anchor_indices, source_unit_scale, scale_bundle, suffix_mask
from drift.metrics import r2, rmse
from drift.safe_selector import absolute_time_rate


def _point(source, target, anchors):
    rate = absolute_time_rate(source, len(target["W"]))
    rate, _ = tracker.calibrate_rate_scale(
        rate, {i: target["W"][i] for i in anchors}, target["W0"])
    prediction, _ = tracker.integrate(
        rate, np.full(len(rate), 1e-9), target["W0"],
        anchors={i: target["W"][i] for i in anchors}, meas_noise=1e-5)
    return prediction


def _scale(target, anchors):
    gaps = np.diff(target["W"][[0] + list(anchors)])
    floor = max(float(np.median(np.abs(gaps))), 1e-8)
    horizon = np.maximum(np.arange(len(target["W"])) - anchors[-1], 1)
    return floor * np.sqrt(horizon)


def _trajectory_score(target, prediction, anchors):
    mask = suffix_mask(len(target["W"]), anchors)
    scale = _scale(target, anchors)
    return float(np.max(np.abs(target["W"][mask] - prediction[mask]) / scale[mask]))


def main():
    raw_source = get_parameter_dataset("DRP_S4")
    factor = source_unit_scale([raw_source])
    source = scale_bundle(raw_source, factor)
    calibration = [scale_bundle(get_exchangeable_dataset(n), factor)
                   for n in CALIBRATION_NAMES]
    targets = [scale_bundle(get_exchangeable_dataset(n), factor)
               for n in TARGET_NAMES]
    calibration_rows = []
    for target in calibration:
        anchors = prefix_anchor_indices(len(target["W"]), 12, 0.20)
        prediction = _point(source, target, anchors)
        calibration_rows.append({
            "trajectory": target["cond"],
            "score": _trajectory_score(target, prediction, anchors),
            "parameters": str(target["parameters"].tolist()), "seed": target["seed"],
        })
    q = max(row["score"] for row in calibration_rows)
    rows = []
    for target in targets:
        anchors = prefix_anchor_indices(len(target["W"]), 12, 0.20)
        mask = suffix_mask(len(target["W"]), anchors)
        prediction = _point(source, target, anchors)
        scale = _scale(target, anchors)
        lower, upper = prediction - q * scale, prediction + q * scale
        covered = ((target["W"] >= lower) & (target["W"] <= upper))[mask]
        span = max(float(np.ptp(target["W"][mask])), 1e-8)
        rows.append({
            "trajectory": target["cond"], "path_coverage": float(np.all(covered)),
            "point_coverage": float(np.mean(covered)),
            "normalized_width": float(np.mean((upper - lower)[mask]) / span),
            "R2": r2(target["W"][mask], prediction[mask]),
            "normalized_RMSE": rmse(target["W"][mask], prediction[mask]) / span,
            "test_score": _trajectory_score(target, prediction, anchors),
            "calibration_q": q, "parameters": str(target["parameters"].tolist()),
            "seed": target["seed"],
        })
    summary = pd.DataFrame([{
        "n_calibration": len(calibration), "n_test": len(targets),
        "finite_sample_marginal_level": len(calibration) / (len(calibration) + 1),
        "empirical_path_coverage": float(np.mean([r["path_coverage"] for r in rows])),
        "empirical_point_coverage": float(np.mean([r["point_coverage"] for r in rows])),
        "mean_normalized_width": float(np.mean([r["normalized_width"] for r in rows])),
        "mean_R2": float(np.mean([r["R2"] for r in rows])),
        "calibration_q": q,
    }])
    output = os.path.join(C.TAB_DIR, "T25_exchangeable_pde_conformal.xlsx")
    with pd.ExcelWriter(output) as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        pd.DataFrame(rows).to_excel(writer, sheet_name="heldout_targets", index=False)
        pd.DataFrame(calibration_rows).to_excel(writer, sheet_name="calibration", index=False)
    print(summary.to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print("saved:", output)


if __name__ == "__main__":
    main()
