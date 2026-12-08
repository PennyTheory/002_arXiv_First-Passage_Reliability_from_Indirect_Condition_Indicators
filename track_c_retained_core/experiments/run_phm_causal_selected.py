"""PHM causal prefix audit with source-only validation checkpoint selection."""
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from data.loaders import get_dataset
from drift.causal import causal_anchor_controls, prefix_anchor_indices, suffix_mask
from drift.metrics import mae, r2, rmse
from drift.train import train_drift
from experiments.run_causal_prefix import _causal_rate


def main():
    src, val, tgt = get_dataset("c1"), get_dataset("c4"), get_dataset("c6")
    seeds = list(range(41, 51)); rows = []
    for seed in seeds:
        print("[PHM selected]", seed, flush=True)
        model, scaler, _ = train_drift(src, val=val, epochs=300, seed=seed,
                                       verbose=False)
        for fraction in [0.05, 0.10, 0.20, 0.30, 0.40]:
            anchors = prefix_anchor_indices(len(tgt["W"]), 12, fraction)
            mask = suffix_mask(len(tgt["W"]), anchors)
            predictions = {
                "DRIFT-validation-selected": _causal_rate(
                    model, tgt, scaler, anchors, transport=True, seed=seed),
                **causal_anchor_controls(tgt["W"], anchors),
            }
            for method, pred in predictions.items():
                rows.append({"seed": seed, "prefix_fraction": fraction,
                             "method": method,
                             "R2": r2(tgt["W"][mask], pred[mask]),
                             "MAE": mae(tgt["W"][mask], pred[mask]),
                             "RMSE": rmse(tgt["W"][mask], pred[mask])})
    frame = pd.DataFrame(rows)
    summary = (frame.groupby(["prefix_fraction", "method"])
               .agg(n=("R2", "size"), R2_mean=("R2", "mean"),
                    R2_sd=("R2", "std"), MAE_mean=("MAE", "mean"),
                    RMSE_mean=("RMSE", "mean")).reset_index())
    tests = []
    for fraction in sorted(frame.prefix_fraction.unique()):
        model = frame[(frame.prefix_fraction == fraction) &
                      (frame.method == "DRIFT-validation-selected")].sort_values("seed")
        for control in ["PCHIP extrapolation", "Recent positive-rate extrapolation"]:
            base = frame[(frame.prefix_fraction == fraction) &
                         (frame.method == control)].sort_values("seed")
            diff = model.R2.to_numpy() - base.R2.to_numpy()
            tests.append({"prefix_fraction": fraction, "control": control,
                          "mean_difference": diff.mean(),
                          "wilcoxon_p_greater": stats.wilcoxon(
                              diff, alternative="greater").pvalue})
    out = os.path.join(C.TAB_DIR, "T16_phm_causal_validation_selected.xlsx")
    with pd.ExcelWriter(out) as writer:
        frame.to_excel(writer, sheet_name="per_seed", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        pd.DataFrame(tests).to_excel(writer, sheet_name="paired_tests", index=False)
    print(summary.to_string(index=False)); print(pd.DataFrame(tests).to_string(index=False))
    print("saved:", out)


if __name__ == "__main__":
    main()
