"""One-use CET-DRIFT confirmation on locked NASA classic targets."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from data.battery_nasa_classic_cet import (
    ADAPTATION, EVALUABLE_TARGETS, STRUCTURALLY_UNAVAILABLE, VALIDATION, get_dataset,
)
from data.battery_nasa_exposure import get_nasa_exposure_dataset
from data.battery_nasa_pcoe import NASA_TARGETS
from drift.cet_drift import CETDriftEnsemble, DualTransportGate
from experiments.run_nasa_pcoe_prospective_confirmatory import (
    _bootstrap, _hold_last, _metrics, _recent_positive_rate,
)


OUTPUT = os.path.join(C.TAB_DIR, "T44_cet_drift_nasa_classic_locked.xlsx")
METHOD = "Locked CET-DRIFT"
RECENT = "Recent positive prefix rate"
HOLD = "Hold-last"


def _pcoe_cell(name):
    cell = get_nasa_exposure_dataset(name)
    item = dict(cell)
    item["X_cet"] = np.c_[cell["X_exposure"],
                           (cell["X_exposure"][:, -3:] > 0).astype(float)]
    item["delta_percent"] = np.asarray(cell["delta"], float)
    return item


def _pooled(points):
    rows = []
    for method, group in points.groupby("method"):
        y = group.truth.to_numpy(float); q = group.estimate.to_numpy(float)
        rows.append({"method": method, "n_suffix_observations": len(y),
                     "pooled_R2": 1-float(np.sum((q-y)**2))/float(np.sum((y-y.mean())**2)),
                     "pooled_RMSE": float(np.sqrt(np.mean((q-y)**2)))})
    return pd.DataFrame(rows)


def main():
    if os.path.exists(OUTPUT):
        raise FileExistsError(f"locked output already exists: {OUTPUT}")
    adaptation = [get_dataset(n) for n in ADAPTATION]
    validation = [get_dataset(n) for n in VALIDATION]
    source = [_pcoe_cell(n) for n in NASA_TARGETS] + adaptation
    model = CETDriftEnsemble(seeds=(71, 72, 73), hidden_size=32, epochs=160,
                             patience=20, learning_rate=.002,
                             jump_penalty=.002, prior_strength=1.).fit(source, validation)
    gate = DualTransportGate().fit(model, adaptation + validation)
    targets = [get_dataset(n) for n in EVALUABLE_TARGETS]
    rows, points, gates = [], [], []
    for cell in targets:
        decision = gate.evaluate(cell); prediction = decision["prediction"]
        estimates = {METHOD: prediction.mean,
                     RECENT: _recent_positive_rate(cell, prediction.anchors),
                     HOLD: _hold_last(cell, prediction.anchors)}
        gates.append({"target": cell["cond"], "condition": cell["condition"],
                      "support_p": decision["support_p"],
                      "mechanism_p": decision["mechanism_p"],
                      "accepted": decision["accepted"],
                      "suffix_outcome_used": False})
        last = max(prediction.anchors)
        for method, estimate in estimates.items():
            row = {"target": cell["cond"], "condition": cell["condition"],
                   "method": method, "n_anchors": len(prediction.anchors)}
            row.update(_metrics(cell, estimate, prediction.anchors)); rows.append(row)
            for cycle, truth, value in zip(cell["cycle_index"][last+1:],
                                           cell["W"][last+1:], estimate[last+1:]):
                points.append({"target": cell["cond"], "condition": cell["condition"],
                               "method": method, "cycle_index": int(cycle),
                               "truth": float(truth), "estimate": float(value)})
    metrics = pd.DataFrame(rows); point_frame = pd.DataFrame(points); pooled = _pooled(point_frame)
    summary = (metrics.groupby("method", as_index=False)
               .agg(n_cells=("target", "size"), mean_R2=("R2", "mean"),
                    median_R2=("R2", "median"), mean_MAE=("MAE", "mean"),
                    mean_normalized_RMSE=("normalized_RMSE", "mean")))
    condition = (metrics.groupby(["condition", "method"], as_index=False)
                 .agg(n_cells=("target", "size"), mean_R2=("R2", "mean"),
                      mean_normalized_RMSE=("normalized_RMSE", "mean")))
    primary = metrics[metrics.method == METHOD].sort_values("target")
    comparator = metrics[metrics.method == RECENT].sort_values("target")
    difference = comparator.normalized_RMSE.to_numpy()-primary.normalized_RMSE.to_numpy()
    wins = int(np.sum(difference > 0)); mean_r2 = float(primary.R2.mean())
    pooled_r2 = float(pooled.loc[pooled.method == METHOD, "pooled_R2"].iloc[0])
    wp = float(wilcoxon(difference, alternative="greater").pvalue)
    decision = pd.DataFrame([{"n_targets": len(primary), "NRMSE_wins": wins,
        "sign_p": float(binomtest(wins, len(primary), .5, alternative="greater").pvalue),
        "wilcoxon_p": wp, "mean_R2": mean_r2, "pooled_R2": pooled_r2,
        "confirmatory_success": mean_r2 > 0 and pooled_r2 > 0 and wins >= 14 and wp < .05}])
    boot = _bootstrap(metrics.rename(columns={"target":"target"}))
    with pd.ExcelWriter(OUTPUT) as writer:
        decision.to_excel(writer, sheet_name="confirmatory_decision", index=False)
        summary.to_excel(writer, sheet_name="equal_cell_summary", index=False)
        pooled.to_excel(writer, sheet_name="pooled_summary", index=False)
        condition.to_excel(writer, sheet_name="condition_summary", index=False)
        pd.DataFrame(gates).to_excel(writer, sheet_name="dual_gate", index=False)
        pd.DataFrame(model.training_audit_).to_excel(writer, sheet_name="training_audit", index=False)
        pd.DataFrame([{"target": name,
                       "reason": "fewer than five finite positive released capacities",
                       "performance_imputed": False}
                      for name in STRUCTURALLY_UNAVAILABLE]).to_excel(
                          writer, sheet_name="structural_unavailable", index=False)
        metrics.to_excel(writer, sheet_name="cell_metrics", index=False)
        point_frame.to_excel(writer, sheet_name="point_predictions", index=False)
    print(decision.to_string(index=False), flush=True)
    print(summary.to_string(index=False), flush=True)
    print(condition.to_string(index=False), flush=True)


if __name__ == "__main__": main()
