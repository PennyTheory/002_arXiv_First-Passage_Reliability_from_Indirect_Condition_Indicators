"""Post-unlock Bridge-DRIFT identifiability audit and cross-fitted evaluation.

This script never overwrites T44 and makes no prospective-confirmation claim.
LOGO holds out complete experiment groups; peer-CV holds out physical cells while
retaining other cells under the same published protocol.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t as student_t, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from data.battery_bridge import (
    bridge_design, external_rate_prior, joint_protocol_key, load_classic_bridge_cells,
    load_pcoe_bridge_cells, support_audit,
    transport_protocol_key,
)
from drift.bridge_drift import BridgeDriftEnsemble


AUDIT_OUTPUT = os.path.join(C.TAB_DIR, "T47_bridge_identifiability_audit.xlsx")
RESULT_OUTPUT = os.path.join(C.TAB_DIR, "T48_bridge_drift_postunlock_crossfit.xlsx")

BRIDGE = "Bridge-DRIFT"
MIXTURE = "Validation-selected contamination extension"
NO_BRIDGE = "Transition-only ablation"
BRIDGE_RECENT = "Bridge-adjusted recent latent rate"
RECENT = "Recent log-capacity rate"
HOLD = "Hold-last capacity"

GROUP_ORDER = (
    "room_2A_baseline",
    "room_square_wave_4A",
    "43C_4A",
    "room_fixed_load",
    "mixed_temperature_load",
    "4C_mixed_load",
    "4C_1A",
    "4C_2A_interrupted",
    "4C_2A_eol",
)

MODEL_CONFIG = {
    "seeds": (81, 82),
    "hidden_size": 24,
    "epochs": 70,
    "patience": 10,
    "learning_rate": 0.002,
    "jump_penalty": 0.002,
    "rate_penalty": 0.0002,
    "prior_strength": 0.2,
    "student_df": 3.0,
    "commissioning_points": 5,
    "initial_rate": 0.001,
}


def _model(source, validation):
    model = BridgeDriftEnsemble(**MODEL_CONFIG).fit(source, validation)
    model.fit_protocol_support(source)
    return model


def _development_grid(pcoe, classic_by_name, adaptation_names, validation_names):
    """Select capacity only from the historical adaptation/validation roles."""
    source = pcoe + [classic_by_name[name] for name in adaptation_names]
    validation = [classic_by_name[name] for name in validation_names]
    records = []
    for hidden_size in (16, 24, 32):
        config = dict(MODEL_CONFIG)
        config.update({"seeds": (81,), "hidden_size": hidden_size,
                       "epochs": 50, "patience": 8})
        model = BridgeDriftEnsemble(**config).fit(source, validation)
        cell_rmse = []
        for cell in validation:
            prediction = model.predict(cell)
            last = max(prediction.anchors)
            error = (prediction.observed_mean[last + 1:] -
                     cell["capacity"][last + 1:])
            cell_rmse.append(float(np.sqrt(np.mean(error * error))))
        records.append({
            "hidden_size": hidden_size,
            "mean_validation_RMSE_Ah": float(np.mean(cell_rmse)),
            "median_validation_RMSE_Ah": float(np.median(cell_rmse)),
            "mean_validation_loss": float(np.mean([
                row["validation_loss"] for row in model.training_audit_])),
            "target_suffix_used": False,
        })
        print(f"[Bridge-DRIFT] development hidden={hidden_size} "
              f"RMSE={np.mean(cell_rmse):.6f}", flush=True)
    selected = min(records, key=lambda row: row["mean_validation_RMSE_Ah"])
    return pd.DataFrame(records), int(selected["hidden_size"])


def _recent(cell, anchors):
    known = np.asarray(sorted(set([0] + list(anchors))), int)
    cycle = np.asarray(cell["cycle_index"], float)
    log_capacity = np.log(np.maximum(np.asarray(cell["capacity"], float), 1e-8))
    slopes = np.diff(log_capacity[known]) / np.maximum(np.diff(cycle[known]), 1.0)
    slopes = slopes[np.isfinite(slopes)]
    slope = min(float(np.median(slopes[-3:])) if len(slopes) else 0.0, 0.0)
    last = int(max(anchors))
    estimate = np.asarray(cell["capacity"], float).copy()
    estimate[last + 1:] = np.exp(
        log_capacity[last] + slope * (cycle[last + 1:] - cycle[last]))
    return estimate


def _bridge_recent(cell, prediction):
    factor = prediction.observed_mean / np.maximum(prediction.reference_mean, 1e-8)
    corrected = np.asarray(cell["capacity"], float) / np.maximum(factor, 1e-8)
    known = np.asarray(sorted(set([0] + prediction.anchors)), int)
    cycle = np.asarray(cell["cycle_index"], float)
    log_capacity = np.log(np.maximum(corrected, 1e-8))
    slopes = np.diff(log_capacity[known]) / np.maximum(np.diff(cycle[known]), 1.0)
    slopes = slopes[np.isfinite(slopes)]
    slope = min(float(np.median(slopes[-3:])) if len(slopes) else 0.0, 0.0)
    last = int(max(prediction.anchors))
    estimate = np.asarray(cell["capacity"], float).copy()
    reference = np.exp(
        log_capacity[last] + slope * (cycle[last + 1:] - cycle[last]))
    estimate[last + 1:] = reference * factor[last + 1:]
    return estimate


def _crps_from_interval(truth, mean, lower, upper, df=3.0, samples=101):
    truth = np.asarray(truth, float)
    center = np.log(np.maximum(mean, 1e-8))
    quantile = float(student_t.ppf(.95, df))
    half = np.maximum(
        center - np.log(np.maximum(lower, 1e-8)),
        np.log(np.maximum(upper, 1e-8)) - center,
    )
    scale = half / max(quantile, 1e-8)
    probability = (np.arange(samples) + .5) / samples
    draws = np.exp(center[:, None] + scale[:, None] *
                   student_t.ppf(probability, df)[None])
    first = np.mean(np.abs(draws - truth[:, None]), axis=1)
    ordered = np.sort(draws, axis=1)
    weights = 2 * np.arange(1, samples + 1) - samples - 1
    pair = 2.0 * np.sum(ordered * weights[None], axis=1) / (samples * samples)
    return float(np.mean(first - .5 * pair))


def _metrics(cell, estimate, anchors, lower=None, upper=None):
    last = int(max(anchors))
    truth = np.asarray(cell["capacity"], float)[last + 1:]
    estimate = np.asarray(estimate, float)[last + 1:]
    error = estimate - truth
    denominator = float(np.sum((truth - truth.mean()) ** 2))
    baseline = float(np.median(np.asarray(cell["capacity"], float)[:5]))
    row = {
        "R2": 1.0 - float(error @ error) / denominator
        if denominator > 1e-12 else np.nan,
        "MAE_Ah": float(np.mean(np.abs(error))),
        "RMSE_Ah": float(np.sqrt(np.mean(error * error))),
        "normalized_RMSE": float(np.sqrt(np.mean(error * error))) /
        max(baseline, 1e-8),
        "relative_MAE": float(np.mean(np.abs(error) /
                                      np.maximum(np.abs(truth), 1e-4))),
        "n_suffix": int(len(truth)),
        "commissioning_capacity": baseline,
    }
    if lower is not None and upper is not None:
        lower = np.asarray(lower, float)[last + 1:]
        upper = np.asarray(upper, float)[last + 1:]
        covered = (truth >= lower) & (truth <= upper)
        row.update({
            "PICP90": float(np.mean(covered)),
            "complete_suffix_covered": bool(np.all(covered)),
            "normalized_width90": float(np.mean(upper - lower)) /
            max(baseline, 1e-8),
            "CRPS_Ah": _crps_from_interval(
                truth, estimate, lower, upper),
        })
    else:
        row.update({"PICP90": np.nan, "complete_suffix_covered": np.nan,
                    "normalized_width90": np.nan, "CRPS_Ah": np.nan})
    return row


def _scenario_protocols(cell, source, last):
    values = np.concatenate([c["U_protocol"] for c in source])
    low = np.quantile(values, .05, axis=0)
    high = np.quantile(values, .95, axis=0)
    scenarios = []
    for cold in (True, False):
        for high_load in (True, False):
            protocol = np.asarray(cell["U_protocol"], float).copy()
            protocol[last + 1:, 0] = low[0] if cold else high[0]
            columns = [1, 2, 3]
            protocol[last + 1:, columns] = (
                high[columns] if high_load else low[columns])
            # The cell-specific cutoff is known even when future T/load is not.
            protocol[:, 4] = cell["U_protocol"][:, 4]
            protocol[:, 5] = 1.0
            scenarios.append(protocol.astype(np.float32))
    return scenarios


def _graph_support(cell, source, last):
    by_key = defaultdict(set)
    by_transport_key = defaultdict(set)
    for source_cell in source:
        for row in source_cell["U_protocol"]:
            by_key[joint_protocol_key(row)].add(source_cell["cond"])
            by_transport_key[transport_protocol_key(row)].add(source_cell["cond"])

    def fraction(rows, key_function, reference):
        keys = [key_function(row) for row in rows]
        return float(np.mean([len(reference[key]) >= 2 for key in keys]))

    return {
        "prefix_joint_graph_supported_fraction": fraction(
            cell["U_protocol"][:last + 1], joint_protocol_key, by_key),
        "reference_joint_graph_supported_fraction": fraction(
            cell["U_protocol"], joint_protocol_key, by_key),
        "prefix_transport_supported_fraction": fraction(
            cell["U_protocol"][:last + 1], transport_protocol_key,
            by_transport_key),
        "conditional_transport_supported_fraction": fraction(
            cell["U_protocol"], transport_protocol_key, by_transport_key),
    }


def _evaluate_fold(protocol_name, fold_name, model, targets, source,
                   rows, points, latent_rows, support_rows, scenario_rows):
    for cell in targets:
        prediction = model.predict(cell)
        mixture_prediction = model.predict(
            cell, use_contamination=model.validation_selected_contamination_)
        decision = model.safe_decision(cell, prediction)
        last = int(max(prediction.anchors))
        graph = _graph_support(cell, source, last)
        estimates = {
            BRIDGE: (prediction.observed_mean, decision["lower"], decision["upper"]),
            MIXTURE: (mixture_prediction.observed_mean, None, None),
            NO_BRIDGE: (prediction.reference_mean, None, None),
            BRIDGE_RECENT: (_bridge_recent(cell, prediction), None, None),
            RECENT: (_recent(cell, prediction.anchors), None, None),
            HOLD: (np.r_[cell["capacity"][:last + 1], np.full(
                len(cell["capacity"]) - last - 1, cell["capacity"][last])],
                   None, None),
        }
        for method, (estimate, lower, upper) in estimates.items():
            row = {"protocol": protocol_name, "fold": fold_name,
                   "target": cell["cond"], "condition": cell["condition"],
                   "method": method, "n_anchors": len(prediction.anchors)}
            row.update(_metrics(cell, estimate, prediction.anchors, lower, upper))
            rows.append(row)
            for index in range(last + 1, len(cell["capacity"])):
                points.append({
                    "protocol": protocol_name, "fold": fold_name,
                    "target": cell["cond"], "condition": cell["condition"],
                    "method": method, "cycle_index": int(cell["cycle_index"][index]),
                    "truth": float(cell["capacity"][index]),
                    "estimate": float(estimate[index]),
                    "lower": float(lower[index]) if lower is not None else np.nan,
                    "upper": float(upper[index]) if upper is not None else np.nan,
                })
        latent_rows.append({
            "protocol": protocol_name, "fold": fold_name,
            "target": cell["cond"],
            "latent_monotone": bool(np.all(np.diff(prediction.latent_mean) >= -1e-10)),
            "latent_terminal": float(prediction.latent_mean[-1]),
            "reference_initial": float(prediction.reference_mean[0]),
            "reference_terminal": float(prediction.reference_mean[-1]),
            "mean_jump_probability": float(np.mean(prediction.jump_probability)),
            "max_jump_probability": float(np.max(prediction.jump_probability)),
            "mean_contamination_probability": float(np.mean(
                prediction.contamination_probability)),
            "contamination_multiplier": prediction.contamination_multiplier,
        })
        support_rows.append({
            "protocol": protocol_name, "fold": fold_name,
            "target": cell["cond"], "condition": cell["condition"],
            "support_score": decision["support_score"],
            "support_threshold": decision["support_threshold"],
            "support_p": decision["support_p"],
            "marginal_rank_accepted": decision["accepted"],
            **graph,
            "observed_capacity_accepted": bool(decision["accepted"] and
                graph["conditional_transport_supported_fraction"] == 1.0),
            "reference_state_accepted": bool(decision["accepted"] and
                graph["reference_joint_graph_supported_fraction"] == 1.0),
            "recommended_observed_output": ("point_interval" if decision["accepted"] and
                graph["conditional_transport_supported_fraction"] == 1.0
                else "scenario_set_or_abstain"),
            "recommended_reference_output": ("point_interval" if decision["accepted"] and
                graph["reference_joint_graph_supported_fraction"] == 1.0
                else "partial_identification_set"),
            "interval_inflation": decision["inflation"],
            "suffix_outcome_used": False,
        })
        scenarios = _scenario_protocols(cell, source, last)
        envelope = model.scenario_envelope(
            cell, scenarios, anchors=prediction.anchors)
        truth = np.asarray(cell["capacity"], float)[last + 1:]
        lower = envelope["lower"][last + 1:]
        upper = envelope["upper"][last + 1:]
        scenario_rows.append({
            "protocol": protocol_name, "fold": fold_name,
            "target": cell["cond"],
            "scenario_scope": "unknown future observation T/load; realized aging exposure",
            "n_scenarios": len(scenarios),
            "PICP90": float(np.mean((truth >= lower) & (truth <= upper))),
            "complete_suffix_covered": bool(np.all((truth >= lower) & (truth <= upper))),
            "normalized_width90": float(np.mean(upper - lower) /
                                        max(np.median(cell["capacity"][:5]), 1e-8)),
        })


def _summaries(metrics, points):
    summary = (metrics.groupby(["protocol", "method"], as_index=False)
               .agg(n_cells=("target", "size"), finite_R2=("R2", "count"),
                    mean_R2=("R2", "mean"), median_R2=("R2", "median"),
                    mean_MAE_Ah=("MAE_Ah", "mean"),
                    mean_RMSE_Ah=("RMSE_Ah", "mean"),
                    mean_normalized_RMSE=("normalized_RMSE", "mean"),
                    mean_PICP90=("PICP90", "mean"),
                    complete_suffix_coverage=("complete_suffix_covered", "mean"),
                    mean_normalized_width90=("normalized_width90", "mean"),
                    mean_CRPS_Ah=("CRPS_Ah", "mean")))
    pooled_rows = []
    for (protocol, method), group in points.groupby(["protocol", "method"]):
        truth = group["truth"].to_numpy(float)
        estimate = group["estimate"].to_numpy(float)
        denominator = float(np.sum((truth - truth.mean()) ** 2))
        pooled_rows.append({
            "protocol": protocol, "method": method,
            "n_suffix_observations": len(group),
            "pooled_R2": 1.0 - float(np.sum((estimate - truth) ** 2)) /
            denominator if denominator > 1e-12 else np.nan,
            "pooled_RMSE_Ah": float(np.sqrt(np.mean((estimate - truth) ** 2))),
        })
    paired_rows = []
    for protocol, group in metrics.groupby("protocol"):
        primary = group[group.method == BRIDGE].sort_values("target")
        for comparator in (BRIDGE_RECENT, RECENT, HOLD, NO_BRIDGE, MIXTURE):
            control = group[group.method == comparator].sort_values("target")
            if list(primary.target) != list(control.target):
                raise RuntimeError("paired target order mismatch")
            difference = (control.RMSE_Ah.to_numpy(float) -
                          primary.RMSE_Ah.to_numpy(float))
            wins = int(np.sum(difference > 0))
            try:
                wilcoxon_p = float(wilcoxon(
                    difference, alternative="greater").pvalue)
            except ValueError:
                wilcoxon_p = np.nan
            paired_rows.append({
                "protocol": protocol, "primary": BRIDGE,
                "comparator": comparator, "n_cells": len(difference),
                "RMSE_wins": wins,
                "sign_p": float(binomtest(
                    wins, len(difference), .5, alternative="greater").pvalue),
                "wilcoxon_p": wilcoxon_p,
                "mean_RMSE_difference_Ah": float(np.mean(difference)),
            })
    return summary, pd.DataFrame(pooled_rows), pd.DataFrame(paired_rows)


def main():
    from data.battery_nasa_classic_cet import ADAPTATION, VALIDATION

    classic = load_classic_bridge_cells()
    pcoe = load_pcoe_bridge_cells()
    external_prior = external_rate_prior()
    # HAIRLAB/MIT inform only a weak starting rate; all weights are learned from
    # the declared NASA sources and no incompatible curve coordinates are pooled.
    MODEL_CONFIG["initial_rate"] = max(external_prior["q90"], 1e-5)
    by_group = defaultdict(list)
    for cell in classic:
        by_group[cell["condition"]].append(cell)
    for group in by_group:
        by_group[group] = sorted(by_group[group], key=lambda cell: cell["cond"])

    development, selected_hidden = _development_grid(
        pcoe, {cell["cond"]: cell for cell in classic}, ADAPTATION, VALIDATION)
    MODEL_CONFIG["hidden_size"] = selected_hidden
    audit = support_audit(classic)
    audit_frame = pd.DataFrame([{
        **audit.__dict__,
        "singular_values": repr(audit.singular_values),
        "component_sizes": repr(audit.component_sizes),
        "interpretation": "joint protocol graph disconnected; point bridge not globally identified",
    }])
    cell_audit = pd.DataFrame([{
        "target": cell["cond"], "condition": cell["condition"],
        "n_capacity": len(cell["capacity"]),
        "n_temperatures": len(np.unique(cell["U_protocol"][:, 0])),
        "current_rms_span": float(np.ptp(cell["U_protocol"][:, 2])),
        "cutoff_V": float(cell["U_protocol"][0, 4]),
        "early_current_available_fraction": float(np.mean(cell["U_protocol"][:, 5])),
        "capacity_trace_used": cell["capacity_trace_used"],
        "discharge_duration_used": cell["discharge_duration_used"],
    } for cell in classic])
    with pd.ExcelWriter(AUDIT_OUTPUT) as writer:
        audit_frame.to_excel(writer, sheet_name="identifiability", index=False)
        cell_audit.to_excel(writer, sheet_name="cell_protocol_audit", index=False)
        pd.DataFrame([external_prior]).to_excel(
            writer, sheet_name="HAIRLAB_MIT_rate_prior", index=False)
        development.to_excel(writer, sheet_name="development_selection", index=False)
        pd.DataFrame([{
            "classic_cells": len(classic), "classic_observations": sum(
                len(cell["capacity"]) for cell in classic),
            "pcoe_reference_cells": len(pcoe),
            "prediction_origin_seconds": 20,
            "current_discharge_capacity_or_duration_used": False,
            "status": "post-unlock structural audit",
        }]).to_excel(writer, sheet_name="filtration", index=False)

    rows, points, latent_rows, support_rows, scenario_rows = [], [], [], [], []
    fold_rows, training_rows = [], []
    # Whole experiment-group holdout: unseen-protocol transport.
    for index, target_group in enumerate(GROUP_ORDER):
        validation_group = GROUP_ORDER[(index - 1) % len(GROUP_ORDER)]
        targets = by_group[target_group]
        validation = by_group[validation_group]
        source_classic = [cell for group in GROUP_ORDER
                          if group not in (target_group, validation_group)
                          for cell in by_group[group]]
        source = pcoe + source_classic
        print(f"[Bridge-DRIFT] LOGO target={target_group} val={validation_group} "
              f"source_cells={len(source)}", flush=True)
        model = _model(source, validation)
        fold = f"logo-{index + 1}"
        fold_rows.append({"protocol": "LOGO-unseen-protocol", "fold": fold,
                          "target_group": target_group,
                          "validation_group": validation_group,
                          "n_source": len(source), "n_validation": len(validation),
                          "n_target": len(targets)})
        for record in model.training_audit_:
            training_rows.append({"protocol": "LOGO-unseen-protocol",
                                  "fold": fold, **record,
                                  "contamination_selected": model.validation_selected_contamination_,
                                  "validation_mixture_RMSE_Ah": model.validation_mixture_RMSE_,
                                  "validation_clean_RMSE_Ah": model.validation_clean_RMSE_,
                                  "contamination_prevalence": model.contamination_prevalence_,
                                  "contamination_multiplier": model.contamination_multiplier_,
                                  "point_log_radius": model.calibration_point_radius_,
                                  "path_log_radius": model.calibration_path_radius_})
        _evaluate_fold("LOGO-unseen-protocol", fold, model, targets, source,
                       rows, points, latent_rows, support_rows, scenario_rows)

    # Four stratified folds: held physical cells with same-protocol peers.
    for fold_index in range(4):
        targets, validation, source_classic = [], [], []
        for group in GROUP_ORDER:
            cells = by_group[group]
            if fold_index < len(cells):
                targets.append(cells[fold_index])
            remaining = [cell for position, cell in enumerate(cells)
                         if position != fold_index]
            if remaining:
                validation.append(remaining[fold_index % len(remaining)])
                source_classic.extend(remaining[:fold_index % len(remaining)] +
                                      remaining[fold_index % len(remaining) + 1:])
        source = pcoe + source_classic
        fold = f"peer-{fold_index + 1}"
        print(f"[Bridge-DRIFT] peer-CV fold={fold_index + 1} "
              f"source_cells={len(source)} target_cells={len(targets)}", flush=True)
        model = _model(source, validation)
        fold_rows.append({"protocol": "peer-CV-same-protocol", "fold": fold,
                          "target_group": "stratified all groups",
                          "validation_group": "one non-target peer per group",
                          "n_source": len(source), "n_validation": len(validation),
                          "n_target": len(targets)})
        for record in model.training_audit_:
            training_rows.append({"protocol": "peer-CV-same-protocol",
                                  "fold": fold, **record,
                                  "contamination_selected": model.validation_selected_contamination_,
                                  "validation_mixture_RMSE_Ah": model.validation_mixture_RMSE_,
                                  "validation_clean_RMSE_Ah": model.validation_clean_RMSE_,
                                  "contamination_prevalence": model.contamination_prevalence_,
                                  "contamination_multiplier": model.contamination_multiplier_,
                                  "point_log_radius": model.calibration_point_radius_,
                                  "path_log_radius": model.calibration_path_radius_})
        _evaluate_fold("peer-CV-same-protocol", fold, model, targets, source,
                       rows, points, latent_rows, support_rows, scenario_rows)

    metrics = pd.DataFrame(rows)
    point_frame = pd.DataFrame(points)
    summary, pooled, paired = _summaries(metrics, point_frame)
    with pd.ExcelWriter(RESULT_OUTPUT) as writer:
        pd.DataFrame([{"status": "post-unlock exploratory cross-fitting",
                       **{key: repr(value) if isinstance(value, tuple) else value
                          for key, value in MODEL_CONFIG.items()}}]).to_excel(
                              writer, sheet_name="model_config", index=False)
        pd.DataFrame(fold_rows).to_excel(writer, sheet_name="fold_audit", index=False)
        pd.DataFrame(training_rows).to_excel(
            writer, sheet_name="training_audit", index=False)
        summary.to_excel(writer, sheet_name="equal_cell_summary", index=False)
        pooled.to_excel(writer, sheet_name="pooled_summary", index=False)
        paired.to_excel(writer, sheet_name="paired_tests", index=False)
        pd.DataFrame(support_rows).to_excel(
            writer, sheet_name="support_decisions", index=False)
        pd.DataFrame(scenario_rows).to_excel(
            writer, sheet_name="unknown_protocol_sets", index=False)
        pd.DataFrame(latent_rows).to_excel(
            writer, sheet_name="latent_reference_audit", index=False)
        metrics.to_excel(writer, sheet_name="cell_metrics", index=False)
        point_frame.to_excel(writer, sheet_name="point_predictions", index=False)
    print(summary.to_string(index=False), flush=True)
    print(pooled.to_string(index=False), flush=True)
    print(paired.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
