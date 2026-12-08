"""Leakage-free FEMTO-v3 trajectory-level conformal calibration."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from data.femto import (CALIBRATION_NAMES, SOURCE_NAMES, TARGET_NAMES,
                        VALIDATION_NAMES, get_femto_dataset)
from drift.causal import prefix_anchor_indices, scale_bundle, source_unit_scale, suffix_mask
from drift.partial_identification import identified_envelope, interval_metrics, minimum_feasible_tolerance
from experiments.run_identified_envelopes import (_calibrated_bounds,
                                                   _calibration_scale,
                                                   _finite_quantile,
                                                   _grid)


def _pool(sources):
    first = sources[0]
    return {"cond": "FEMTO-v3-pooled", "X": np.concatenate([x["X"] for x in sources]),
            "delta": np.concatenate([x["delta"] for x in sources]),
            "W": np.concatenate([x["W"] for x in sources]),
            "W0": float(first["W0"]), "feature_names": first["feature_names"]}


def _fit_rate(source):
    model = ExtraTreesRegressor(
        n_estimators=500, min_samples_leaf=5, max_features=0.7,
        random_state=42, n_jobs=-1).fit(source["X"], source["delta"])

    def predict(bundle):
        rate = np.maximum(model.predict(bundle["X"]), 0.0)
        rate[0] = 0.0
        return rate
    return predict


def _envelope(bundle, rate, parameters, *, restore=False):
    anchors = prefix_anchor_indices(len(bundle["W"]), 12, 0.20)
    mask = suffix_mask(len(bundle["W"]), anchors)
    effective = dict(parameters)
    lower, upper, identified = identified_envelope(
        rate, bundle["W"], anchors, float(bundle["W0"]), **effective)
    alarm = False
    required = float(parameters["relative_tolerance"])
    if restore and not identified.feasible:
        required = minimum_feasible_tolerance(
            rate, bundle["W"], anchors, float(bundle["W0"]), **parameters)
        if np.isfinite(required):
            effective["relative_tolerance"] = max(
                effective["relative_tolerance"], 1.001 * required + 1e-8)
            lower, upper, identified = identified_envelope(
                rate, bundle["W"], anchors, float(bundle["W0"]), **effective)
            alarm = required > float(parameters["relative_tolerance"])
    return anchors, mask, lower, upper, identified, {
        "transport_alarm": alarm, "required_tolerance": required,
        "effective_tolerance": effective["relative_tolerance"],
    }


def _outside_scores(y, lower, upper, anchors, mask):
    scale = _calibration_scale(lower, upper, y, anchors)
    outside = np.maximum.reduce([lower - y, y - upper, np.zeros(len(y))])
    valid = np.asarray(mask, bool) & np.isfinite(outside + scale) & (scale > 0)
    return outside[valid] / scale[valid]


def main():
    factor = source_unit_scale([get_femto_dataset(n) for n in SOURCE_NAMES])
    sources = [scale_bundle(get_femto_dataset(n), factor) for n in SOURCE_NAMES]
    validation = scale_bundle(get_femto_dataset(VALIDATION_NAMES[0]), factor)
    calibration = [scale_bundle(get_femto_dataset(n), factor) for n in CALIBRATION_NAMES]
    targets = [scale_bundle(get_femto_dataset(n), factor) for n in TARGET_NAMES]
    predictor = _fit_rate(_pool(sources))

    # Hyperparameters are chosen once on the independent validation trajectory.
    validation_rate = predictor(validation)
    grid_rows = []
    for parameters in _grid():
        anchors, mask, lower, upper, identified, audit = _envelope(
            validation, validation_rate, parameters)
        grid_rows.append({**parameters, "feasible": identified.feasible,
                          **interval_metrics(validation["W"], lower, upper, mask),
                          **audit})
    grid = pd.DataFrame(grid_rows)
    feasible = grid[grid["feasible"] & grid["coverage"].notna()]
    covered = feasible[feasible["coverage"] >= 0.95]
    if len(covered):
        chosen = covered.sort_values(
            ["normalized_width", "coverage"], ascending=[True, False]).iloc[0]
    else:
        chosen = feasible.sort_values(
            ["coverage", "normalized_width"], ascending=[False, True]).iloc[0]
    keys = ("n_basis", "min_scale", "max_scale", "relative_tolerance",
            "tv_budget", "floor_fraction")
    parameters = {key: (int(chosen[key]) if key == "n_basis" else float(chosen[key]))
                  for key in keys}

    # One maximum nonconformity score per calibration trajectory.  This is the
    # strongest trajectory-level calibration available from the declared data.
    calibration_rows, all_scores = [], []
    for bundle in calibration:
        rate = predictor(bundle)
        anchors, mask, lower, upper, identified, audit = _envelope(
            bundle, rate, parameters, restore=True)
        scores = _outside_scores(bundle["W"], lower, upper, anchors, mask)
        maximum = float(np.max(scores)) if len(scores) else 0.0
        prefix_span = float(bundle["W"][anchors[-1]] - bundle["W"][0])
        all_scores.append(maximum)
        calibration_rows.append({"trajectory": bundle["cond"], "regime": bundle.get("role"),
                                 "max_score": maximum, "n_scores": len(scores),
                                 "prefix_span": prefix_span,
                                 "structural_feasible": identified.feasible, **audit})
    all_scores = np.asarray(all_scores, float)
    # For n=8, the finite-sample distribution-free conformal level is at most
    # 8/9 for a deterministic maximum.  We therefore label this q explicitly.
    q_trajectory = float(np.max(all_scores))
    q_trajectory_90 = _finite_quantile(all_scores, alpha=0.10)
    # A deliberately labelled operating point for the width/coverage frontier.
    # It is not a 95% guarantee and is reported only to expose the cost of the
    # strict trajectory-max requirement under a short, weakly-informative path.
    q_frontier = float(np.quantile(all_scores, 0.75, method="higher"))

    rows = []
    for bundle in targets:
        rate = predictor(bundle)
        anchors, mask, lower, upper, identified, audit = _envelope(
            bundle, rate, parameters, restore=True)
        scale = _calibration_scale(lower, upper, bundle["W"], anchors)
        target_prefix_span = max(
            float(bundle["W"][anchors[-1]] - bundle["W"][0]), 1e-8)
        local = sorted(
            calibration_rows,
            key=lambda row: abs(np.log(max(row["prefix_span"], 1e-8)) -
                                np.log(target_prefix_span)))[:2]
        q_local = max(row["max_score"] for row in local)
        local_names = ",".join(row["trajectory"] for row in local)
        for method, q in (("Structural", 0.0),
                          ("Trajectory-max conformal (8 trajectories)", q_trajectory),
                          ("Finite-sample trajectory quantile (90%)", q_trajectory_90),
                          ("Trajectory frontier q75 (descriptive)", q_frontier)):
            lo, hi = _calibrated_bounds(lower, upper, scale, q,
                                        bundle["W"], anchors)
            metrics = interval_metrics(bundle["W"], lo, hi, mask)
            suffix = np.asarray(mask, bool)
            point_cover = float(np.mean((bundle["W"][suffix] >= lo[suffix]) &
                                        (bundle["W"][suffix] <= hi[suffix])))
            path_cover = float(np.all((bundle["W"][suffix] >= lo[suffix]) &
                                      (bundle["W"][suffix] <= hi[suffix])))
            rows.append({"target": bundle["cond"], "method": method,
                         "prefix_fraction": 0.20, "q": q,
                         "path_coverage": path_cover, "point_coverage": point_cover,
                         **metrics, **audit})
        lo, hi = _calibrated_bounds(lower, upper, scale, q_local,
                                    bundle["W"], anchors)
        metrics = interval_metrics(bundle["W"], lo, hi, mask)
        suffix = np.asarray(mask, bool)
        rows.append({
            "target": bundle["cond"],
            "method": "Local-information kNN-max (descriptive)",
            "prefix_fraction": 0.20, "q": q_local,
            "local_calibration_paths": local_names,
            "target_prefix_span": target_prefix_span,
            "path_coverage": float(np.all(
                (bundle["W"][suffix] >= lo[suffix]) &
                (bundle["W"][suffix] <= hi[suffix]))),
            "point_coverage": float(np.mean(
                (bundle["W"][suffix] >= lo[suffix]) &
                (bundle["W"][suffix] <= hi[suffix]))),
            **metrics, **audit,
        })

    output = os.path.join(C.TAB_DIR, "T22_femto_v3_trajectory_conformal.xlsx")
    with pd.ExcelWriter(output) as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="target_metrics", index=False)
        pd.DataFrame(calibration_rows).to_excel(writer, sheet_name="calibration_scores", index=False)
        grid.to_excel(writer, sheet_name="validation_grid", index=False)
        pd.DataFrame([{"source_unit_factor": factor, "q_trajectory": q_trajectory,
                       "q_trajectory_90": q_trajectory_90,
                       "n_calibration_trajectories": len(calibration),
                       "q_frontier_75_descriptive": q_frontier,
                       "deterministic_coverage_ceiling": len(calibration) /
                       (len(calibration) + 1), **parameters}]).to_excel(
                           writer, sheet_name="protocol", index=False)
    print("selected", parameters, "q_trajectory", q_trajectory,
          "q_trajectory_90", q_trajectory_90)
    print(pd.DataFrame(rows).to_string(index=False))
    print("saved:", output)


if __name__ == "__main__":
    main()
