"""Repeated-seed evaluation of the causal mechanism-library selector."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.ensemble import ExtraTreesRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from data.diffusion_reaction_parameter import (get_parameter_dataset,
                                               names_for)
from data.femto import (SOURCE_NAMES, TARGET_NAMES, VALIDATION_NAMES,
                        get_femto_dataset)
from data.loaders import get_dataset
from data.xjtu import (SOURCE_NAMES as XJTU_SOURCE_NAMES,
                       TARGET_NAMES as XJTU_TARGET_NAMES,
                       VALIDATION_NAMES as XJTU_VALIDATION_NAMES,
                       get_xjtu_dataset)
from drift import tracker
from drift.causal import (causal_anchor_controls, prefix_anchor_indices,
                          scale_bundle, source_unit_scale, suffix_mask)
from drift.metrics import mae, r2, rmse
from drift.safe_selector import absolute_time_rate, select_rate


SEEDS = list(range(41, 51))
NEAR_OPTIMAL_GRID = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]


def _specifications():
    return {
        "PHM2010": (
            [get_dataset("c1")], [get_dataset("c4")], [get_dataset("c6")]),
        "FEMTO-v3": (
            [get_femto_dataset(name) for name in SOURCE_NAMES],
            [get_femto_dataset(name) for name in VALIDATION_NAMES],
            [get_femto_dataset(name) for name in TARGET_NAMES]),
        "Reaction-diffusion-parameter": (
            [get_parameter_dataset(name) for name in names_for("source")],
            [get_parameter_dataset(name) for name in names_for("validation")],
            [get_parameter_dataset(name) for name in names_for("target")]),
        "XJTU-frozen": (
            [get_xjtu_dataset(name) for name in XJTU_SOURCE_NAMES],
            [get_xjtu_dataset(name) for name in XJTU_VALIDATION_NAMES],
            [get_xjtu_dataset(name) for name in XJTU_TARGET_NAMES]),
    }


def _fit_models(sources, seed):
    models = []
    for source_index, source in enumerate(sources):
        model = ExtraTreesRegressor(
            n_estimators=400, min_samples_leaf=3, max_features=0.7,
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


def _validation_selected_candidate(models, validation):
    """Choose one source mechanism on a complete same-regime validation path."""
    anchors = prefix_anchor_indices(len(validation["W"]), 12, 0.20)
    mask = suffix_mask(len(validation["W"]), anchors)
    scored = []
    for name, source, kind, rate in _candidates(models, validation):
        prediction = _integrate(rate, validation, anchors)
        scored.append((_metrics(validation, prediction, mask)["normalized_RMSE"],
                       name, source, kind))
    return min(scored)


def _integrate(rate, target, anchors):
    anchor_values = {int(i): float(target["W"][i]) for i in anchors}
    rate, _ = tracker.calibrate_rate_scale(
        rate, anchor_values, float(target["W"][0]))
    prediction, _ = tracker.integrate(
        rate, np.full(len(rate), 1e-9), float(target["W"][0]),
        anchors=anchor_values, meas_noise=1e-5)
    return prediction


def _metrics(target, prediction, mask):
    truth = np.asarray(target["W"])[mask]
    estimate = np.asarray(prediction)[mask]
    span = max(float(np.ptp(truth)), 1e-8)
    return {
        "R2": r2(truth, estimate), "MAE": mae(truth, estimate),
        "RMSE": rmse(truth, estimate), "normalized_RMSE": rmse(truth, estimate) / span,
        "endpoint_absolute_error": abs(float(estimate[-1] - truth[-1])),
    }


def _record(rows, family, split, target, seed, method, prediction, mask,
            regime="not_applicable", **audit):
    row = {
        "family": family, "split": split, "target": target["cond"],
        "regime": target.get("regime", regime), "seed": seed,
        "method": method, **audit,
    }
    row.update(_metrics(target, prediction, mask))
    rows.append(row)


def main():
    seeds = [int(value) for value in os.environ.get(
        "SELECTOR_SEEDS", ",".join(map(str, SEEDS))).split(",")]
    fixed_near = os.environ.get("SELECTOR_NEAR_OPTIMAL")
    rows, audits, selections = [], [], []
    for family, (raw_sources, raw_validation, raw_targets) in _specifications().items():
        factor = 1.0 if family == "PHM2010" else source_unit_scale(raw_sources)
        sources = [scale_bundle(bundle, factor) for bundle in raw_sources]
        evaluation = [("validation", bundle) for bundle in raw_validation]
        evaluation += [("target", bundle) for bundle in raw_targets]
        evaluation = [(split, scale_bundle(bundle, factor))
                      for split, bundle in evaluation]
        validations = [bundle for split, bundle in evaluation
                       if split == "validation"]
        print(f"[{family}] source unit={factor:.8g}", flush=True)
        for seed in seeds:
            models = _fit_models(sources, seed)
            regime_choices = {}
            for validation in validations:
                if "condition" in validation:
                    regime_choices[validation["condition"]] = (
                        _validation_selected_candidate(models, validation))
            if fixed_near is None:
                candidates_grid = NEAR_OPTIMAL_GRID
            else:
                candidates_grid = [float(fixed_near)]
            validation_scores = []
            for near_optimal in candidates_grid:
                errors = []
                for validation in validations:
                    anchors = prefix_anchor_indices(len(validation["W"]), 12, 0.20)
                    mask = suffix_mask(len(validation["W"]), anchors)
                    rate, _ = select_rate(
                        _candidates(models, validation), sources, validation,
                        anchors, near_optimal=near_optimal)
                    prediction = _integrate(rate, validation, anchors)
                    errors.append(_metrics(
                        validation, prediction, mask)["normalized_RMSE"])
                validation_scores.append((float(np.mean(errors)), near_optimal))
            _, selected_near = min(validation_scores)
            selections.append({
                "family": family, "seed": seed,
                "selected_near_optimal": selected_near,
                **{f"validation_nrmse_eps_{value:g}": score
                   for score, value in validation_scores},
            })
            for split, target in evaluation:
                anchors = prefix_anchor_indices(len(target["W"]), 12, 0.20)
                mask = suffix_mask(len(target["W"]), anchors)
                candidates = _candidates(models, target)
                rate, info = select_rate(candidates, sources, target, anchors,
                                         near_optimal=selected_near)
                prediction = _integrate(rate, target, anchors)
                _record(
                    rows, family, split, target, seed,
                    "Selective mechanism transport", prediction, mask,
                    accepted=info["accepted"], selected=info["selected"],
                    selected_source=info["selected_source"],
                    selected_kind=info["selected_kind"],
                    rolling_loss=info["selected_loss"],
                    fallback_loss=info["fallback_loss"],
                    ambiguity_size=info["ambiguity_size"],
                    covariate_override=info["covariate_override"],
                    nearest_margin=info["nearest_margin"],
                    margin_threshold=info["margin_threshold"])
                for candidate in info["candidate_audit"]:
                    audits.append({
                        "family": family, "split": split,
                        "target": target["cond"], "seed": seed,
                        **{key: value for key, value in candidate.items()
                           if key != "rate"},
                    })
                controls = causal_anchor_controls(target["W"], anchors)
                for method in ("Hold-last", "Linear-time extrapolation",
                               "Recent positive-rate extrapolation",
                               "PCHIP extrapolation"):
                    _record(rows, family, split, target, seed, method,
                            controls[method], mask)
                if split == "target" and target.get("condition") in regime_choices:
                    _, selected_name, selected_source, selected_kind = regime_choices[
                        target["condition"]]
                    candidate = next(
                        item for item in candidates
                        if item[0] == selected_name and item[1] == selected_source and
                        item[2] == selected_kind)
                    prediction = _integrate(candidate[3], target, anchors)
                    _record(
                        rows, family, split, target, seed,
                        "Same-regime validation-selected mechanism (post-unlock)",
                        prediction, mask, accepted=True, selected=selected_name,
                        selected_source=selected_source, selected_kind=selected_kind,
                        rolling_loss=np.nan, fallback_loss=np.nan,
                        ambiguity_size=np.nan)

    frame = pd.DataFrame(rows)
    target_frame = frame[frame["split"] == "target"].copy()
    summary = (target_frame.groupby(["family", "regime", "method"])
               .agg(n=("R2", "size"), R2_mean=("R2", "mean"),
                    R2_sd=("R2", "std"), normalized_RMSE_mean=("normalized_RMSE", "mean"),
                    endpoint_error_mean=("endpoint_absolute_error", "mean"),
                    acceptance_rate=("accepted", "mean"))
               .reset_index())
    comparisons, trajectory_comparisons = [], []
    for family, group in target_frame.groupby("family"):
        selected = group[group["method"] == "Selective mechanism transport"]
        for baseline in ("Hold-last", "Linear-time extrapolation",
                         "Recent positive-rate extrapolation", "PCHIP extrapolation"):
            control = group[group["method"] == baseline]
            paired = selected.merge(
                control, on=["family", "target", "seed"], suffixes=("_model", "_base"))
            differences = paired["normalized_RMSE_model"] - paired["normalized_RMSE_base"]
            try:
                pvalue = float(wilcoxon(differences, alternative="less").pvalue)
            except ValueError:
                pvalue = np.nan
            comparisons.append({
                "family": family, "baseline": baseline, "n": len(paired),
                "inference_unit": "algorithmic seed-target pair; trajectories not independent",
                "mean_delta_normalized_RMSE": float(differences.mean()),
                "median_delta_normalized_RMSE": float(differences.median()),
                "wins": int((differences < 0).sum()), "ties": int((differences == 0).sum()),
                "one_sided_wilcoxon_p": pvalue,
            })
            trajectory_paired = (paired.groupby("target")
                                 .agg(model=("normalized_RMSE_model", "mean"),
                                      control=("normalized_RMSE_base", "mean"))
                                 .reset_index())
            trajectory_delta = trajectory_paired["model"] - trajectory_paired["control"]
            non_ties = trajectory_delta[trajectory_delta != 0]
            wins = int((non_ties < 0).sum())
            sign_p = (float(binomtest(wins, len(non_ties), 0.5,
                                      alternative="greater").pvalue)
                      if len(non_ties) else np.nan)
            trajectory_comparisons.append({
                "family": family, "baseline": baseline,
                "n_independent_targets": len(trajectory_delta),
                "wins": wins, "losses": int((non_ties > 0).sum()),
                "ties": int((trajectory_delta == 0).sum()),
                "mean_delta_normalized_RMSE": float(trajectory_delta.mean()),
                "one_sided_sign_test_p": sign_p,
            })
    output = os.path.join(C.TAB_DIR, "T27_post_unlock_mechanism_selector.xlsx")
    with pd.ExcelWriter(output) as writer:
        frame.to_excel(writer, sheet_name="all_metrics", index=False)
        target_frame.to_excel(writer, sheet_name="heldout_targets", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        pd.DataFrame(comparisons).to_excel(writer, sheet_name="paired_tests", index=False)
        pd.DataFrame(trajectory_comparisons).to_excel(
            writer, sheet_name="trajectory_tests", index=False)
        pd.DataFrame(audits).to_excel(writer, sheet_name="candidate_audit", index=False)
        pd.DataFrame(selections).to_excel(writer, sheet_name="validation_selection", index=False)
    print(summary.to_string(index=False), flush=True)
    print(pd.DataFrame(comparisons).to_string(index=False), flush=True)
    print(pd.DataFrame(trajectory_comparisons).to_string(index=False), flush=True)
    print("saved:", output, flush=True)


if __name__ == "__main__":
    main()
