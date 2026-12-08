"""Validation-selected partial-identification envelopes on three data families."""
from __future__ import annotations

import math
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from data.diffusion_reaction import get_diffusion_reaction_dataset
from data.femto import TARGET_NAMES, get_femto_dataset
from data.loaders import get_dataset
from drift.causal import (prefix_anchor_indices, scale_bundle,
                          source_unit_scale, suffix_mask)
from drift.partial_identification import (identified_envelope, interval_metrics,
                                          minimum_feasible_tolerance)


PREFIXES = [0.05, 0.10, 0.20, 0.30, 0.40]


def _specifications():
    return {
        "PHM2010": (
            get_dataset("c1"), get_dataset("c4"), [get_dataset("c6")]),
        "FEMTO": (
            get_femto_dataset("B2_2"),
            get_femto_dataset("B3_1"),
            [get_femto_dataset(name) for name in TARGET_NAMES]),
        "Diffusion-reaction": (
            get_diffusion_reaction_dataset("DR_0000_source"),
            get_diffusion_reaction_dataset("DR_0001_val"),
            [get_diffusion_reaction_dataset(name) for name in
             ("DR_0002_target", "DR_0003_target", "DR_0004_target")]),
    }


def _fit_source_rate(source):
    delta = np.maximum(np.asarray(source["delta"], float), 0.0)
    model = ExtraTreesRegressor(
        n_estimators=300, min_samples_leaf=5, max_features=0.7,
        random_state=42, n_jobs=-1).fit(source["X"], delta)

    def predict(bundle):
        # Tree averaging remains inside the source increment range. The measure
        # floor is added later from prefix values by ``rate_basis``.
        rate = np.maximum(model.predict(bundle["X"]), 0.0)
        rate[0] = 0.0
        return rate

    return predict


def _grid():
    rows = []
    for n_basis in (2, 3, 4):
        for tolerance in (0.10, 0.20, 0.30, 0.50, 1.00):
            for tv_budget in (1.0, 5.0, 20.0):
                for max_scale in (2.0, 5.0, 10.0, 30.0):
                    rows.append({
                        "n_basis": n_basis, "min_scale": 0.0,
                        "max_scale": max_scale,
                        "relative_tolerance": tolerance,
                        "tv_budget": tv_budget, "floor_fraction": 0.01,
                    })
    return rows


def _envelope(bundle, rate, fraction, parameters, *, restore_feasibility=False):
    anchors = prefix_anchor_indices(len(bundle["W"]), 12, fraction)
    mask = suffix_mask(len(bundle["W"]), anchors)
    effective = dict(parameters)
    lower, upper, identified = identified_envelope(
        rate, bundle["W"], anchors, float(bundle["W"][0]), **effective)
    required = float(parameters["relative_tolerance"])
    alarm = False
    if restore_feasibility and not identified.feasible:
        required = minimum_feasible_tolerance(
            rate, bundle["W"], anchors, float(bundle["W"][0]), **parameters)
        if np.isfinite(required):
            effective["relative_tolerance"] = max(
                float(parameters["relative_tolerance"]), 1.001 * required + 1e-8)
            lower, upper, identified = identified_envelope(
                rate, bundle["W"], anchors, float(bundle["W"][0]), **effective)
            alarm = required > float(parameters["relative_tolerance"])
    metrics = interval_metrics(bundle["W"], lower, upper, mask)
    audit = {"required_tolerance": required,
             "effective_tolerance": effective["relative_tolerance"],
             "transport_alarm": alarm}
    return anchors, mask, lower, upper, identified, metrics, audit


def _select_on_validation(validation, rate):
    records = []
    for parameters in _grid():
        anchors, mask, lower, upper, identified, metrics, _ = _envelope(
            validation, rate, 0.20, parameters)
        records.append({**parameters, "feasible": identified.feasible,
                        "message": identified.message, **metrics})
    frame = pd.DataFrame(records)
    feasible = frame[frame["feasible"] & frame["coverage"].notna()].copy()
    if feasible.empty:
        raise RuntimeError("No feasible validation identified set")
    covered = feasible[feasible["coverage"] >= 0.95]
    if len(covered):
        chosen = covered.sort_values(
            ["normalized_width", "n_basis", "relative_tolerance"]).iloc[0]
        rule = "narrowest validation envelope with coverage >= 0.95"
    else:
        chosen = feasible.sort_values(
            ["coverage", "normalized_width"], ascending=[False, True]).iloc[0]
        rule = "highest validation coverage; no candidate reached 0.95"
    keys = ("n_basis", "min_scale", "max_scale", "relative_tolerance",
            "tv_budget", "floor_fraction")
    parameters = {key: (int(chosen[key]) if key == "n_basis" else
                        float(chosen[key])) for key in keys}
    anchors, mask, lower, upper, identified, metrics, audit = _envelope(
        validation, rate, 0.20, parameters)
    return parameters, rule, frame, (anchors, mask, lower, upper, identified,
                                     metrics, audit)


def _calibration_scale(lower, upper, y, anchors):
    midpoint = 0.5 * (lower + upper)
    known = np.asarray([0] + list(anchors), dtype=int)
    gaps = np.diff(np.asarray(y)[known])
    floor = max(float(np.median(np.abs(gaps))), 1e-8)
    return np.maximum(np.abs(midpoint - float(y[anchors[-1]])), floor)


def _outside_scores(y, lower, upper, scale, mask):
    y = np.asarray(y, float)
    outside = np.maximum.reduce([lower - y, y - upper, np.zeros(len(y))])
    valid = np.asarray(mask, bool) & np.isfinite(outside + scale) & (scale > 0)
    return outside[valid] / scale[valid]


def _calibrated_bounds(lower, upper, scale, q, y, anchors):
    """Expand an envelope, then project it onto monotone-state support."""
    lower = np.asarray(lower, float) - float(q) * np.asarray(scale, float)
    upper = np.asarray(upper, float) + float(q) * np.asarray(scale, float)
    last = max(anchors)
    lower[last + 1:] = np.maximum(lower[last + 1:], float(y[last]))
    upper[last + 1:] = np.maximum(upper[last + 1:], lower[last + 1:])
    return lower, upper


def _finite_quantile(scores, alpha=0.05, block_size=None):
    scores = np.asarray(scores, float)
    if block_size and block_size > 1:
        scores = np.asarray([np.max(scores[i:i + block_size])
                             for i in range(0, len(scores), block_size)], float)
    rank = min(len(scores), math.ceil((len(scores) + 1) * (1 - alpha)))
    return float(np.partition(scores, rank - 1)[rank - 1])


def _add_record(records, family, target, fraction, method, feasible,
                metrics, parameters, audit, q=np.nan):
    records.append({
        "family": family, "target": target, "prefix_fraction": fraction,
        "method": method, "feasible": bool(feasible), "calibration_q": q,
        **parameters, **audit, **metrics,
    })


def main():
    records, validation_rows, selection_rows, trajectory_rows = [], [], [], []
    plot_payload = {}
    for family, (raw_source, raw_validation, raw_targets) in _specifications().items():
        factor = 1.0 if family == "PHM2010" else source_unit_scale([raw_source])
        source = scale_bundle(raw_source, factor)
        validation = scale_bundle(raw_validation, factor)
        targets = [scale_bundle(target, factor) for target in raw_targets]
        predict_rate = _fit_source_rate(source)
        validation_rate = predict_rate(validation)
        parameters, rule, grid, validation_result = _select_on_validation(
            validation, validation_rate)
        va, vm, vlo, vhi, identified, validation_metrics, _ = validation_result
        validation_scale = _calibration_scale(vlo, vhi, validation["W"], va)
        scores = _outside_scores(
            validation["W"], vlo, vhi, validation_scale, vm)
        q_point = _finite_quantile(scores)
        q_block = _finite_quantile(scores, block_size=10)
        grid.insert(0, "family", family)
        validation_rows.extend(grid.to_dict("records"))
        selection_rows.append({
            "family": family, "validation": validation["cond"],
            "selection_rule": rule, "source_unit_factor": factor,
            "validation_coverage": validation_metrics["coverage"],
            "validation_normalized_width": validation_metrics["normalized_width"],
            "q_point": q_point, "q_block": q_block, **parameters,
        })
        print(f"[{family}] selected={parameters} q={q_point:.4g}/{q_block:.4g}",
              flush=True)

        for target_index, target in enumerate(targets):
            target_rate = predict_rate(target)
            for fraction in PREFIXES:
                anchors, mask, lower, upper, target_set, metrics, audit = _envelope(
                    target, target_rate, fraction, parameters,
                    restore_feasibility=True)
                _add_record(records, family, target["cond"], fraction,
                            "Structural identified envelope", target_set.feasible,
                            metrics, parameters, audit)
                if target_set.feasible:
                    scale = _calibration_scale(
                        lower, upper, target["W"], anchors)
                    calibrated = {}
                    for name, q in (("Point-calibrated identified envelope", q_point),
                                    ("Block-calibrated identified envelope", q_block)):
                        lo, hi = _calibrated_bounds(
                            lower, upper, scale, q, target["W"], anchors)
                        calibrated[name] = (lo, hi)
                        _add_record(
                            records, family, target["cond"], fraction, name,
                            True, interval_metrics(target["W"], lo, hi, mask),
                            parameters, audit, q=q)
                    if abs(fraction - 0.20) < 1e-12 and target_index == 0:
                        plot_payload[family] = {
                            "target": target, "anchors": anchors,
                            "lower": lower, "upper": upper,
                            "cal_lower": calibrated[
                                "Block-calibrated identified envelope"][0],
                            "cal_upper": calibrated[
                                "Block-calibrated identified envelope"][1],
                        }
                    for i in np.flatnonzero(mask):
                        trajectory_rows.append({
                            "family": family, "target": target["cond"],
                            "prefix_fraction": fraction, "index": int(i),
                            "true": float(target["W"][i]),
                            "lower": float(lower[i]), "upper": float(upper[i]),
                            "block_lower": float(calibrated[
                                "Block-calibrated identified envelope"][0][i]),
                            "block_upper": float(calibrated[
                                "Block-calibrated identified envelope"][1][i]),
                        })

    metrics_frame = pd.DataFrame(records)
    summary = (metrics_frame.groupby(
        ["family", "prefix_fraction", "method"], dropna=False)
        .agg(n_targets=("target", "nunique"), feasible_rate=("feasible", "mean"),
             coverage_mean=("coverage", "mean"),
             coverage_min=("coverage", "min"),
             normalized_width_mean=("normalized_width", "mean"),
             normalized_width_max=("normalized_width", "max"))
        .reset_index())
    output = os.path.join(C.TAB_DIR, "T18_partial_identification_envelopes.xlsx")
    with pd.ExcelWriter(output) as writer:
        metrics_frame.to_excel(writer, sheet_name="target_metrics", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        pd.DataFrame(selection_rows).to_excel(
            writer, sheet_name="validation_selection", index=False)
        pd.DataFrame(validation_rows).to_excel(
            writer, sheet_name="validation_grid", index=False)
        pd.DataFrame(trajectory_rows).to_excel(
            writer, sheet_name="suffix_trajectories", index=False)

    _plot(plot_payload)
    print(summary.to_string(index=False), flush=True)
    print("saved:", output, flush=True)


def _plot(payload):
    order = ["PHM2010", "FEMTO", "Diffusion-reaction"]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.7), constrained_layout=True)
    colors = {"truth": "#202124", "structural": "#2f6f4e",
              "calibrated": "#d58a28", "anchor": "#9c2f2f"}
    for axis, family in zip(axes, order):
        item = payload[family]
        target, anchors = item["target"], item["anchors"]
        x = np.arange(len(target["W"]))
        axis.fill_between(x, item["cal_lower"], item["cal_upper"],
                          color=colors["calibrated"], alpha=0.18,
                          label="Block-calibrated")
        axis.fill_between(x, item["lower"], item["upper"],
                          color=colors["structural"], alpha=0.30,
                          label="Identified set")
        axis.plot(x, target["W"], color=colors["truth"], lw=1.5, label="State")
        axis.scatter(anchors, target["W"][anchors], s=16,
                     color=colors["anchor"], zorder=5, label="Prefix anchors")
        axis.axvline(anchors[-1], color="#6b6b6b", ls="--", lw=0.9)
        axis.set_title(family)
        axis.set_xlabel("Sequence index")
        axis.grid(alpha=0.18, lw=0.6)
    axes[0].set_ylabel("Source-defined state unit")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.06), frameon=False)
    out = os.path.join(C.FIG_DIR, "F36_identified_envelopes.png")
    fig.savefig(out, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out, flush=True)


if __name__ == "__main__":
    main()
