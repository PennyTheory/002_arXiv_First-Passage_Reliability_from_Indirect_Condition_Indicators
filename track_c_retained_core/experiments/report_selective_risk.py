"""Post-unlock information-gated selective-risk audit on XJTU."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from data.xjtu import TARGET_NAMES, VALIDATION_NAMES, get_xjtu_dataset
from drift.causal import prefix_anchor_indices, scale_bundle, source_unit_scale
from data.xjtu import SOURCE_NAMES


def _prefix_span(bundle):
    anchors = prefix_anchor_indices(len(bundle["W"]), 12, 0.20)
    return float(bundle["W"][anchors[-1]] - bundle["W"][0])


def main():
    factor = source_unit_scale([get_xjtu_dataset(n) for n in SOURCE_NAMES])
    validations = [scale_bundle(get_xjtu_dataset(n), factor)
                   for n in VALIDATION_NAMES]
    threshold = float(np.median([_prefix_span(x) for x in validations]))
    table = pd.read_excel(
        os.path.join(C.TAB_DIR, "T27_post_unlock_mechanism_selector.xlsx"),
        sheet_name="heldout_targets")
    method = "Same-regime validation-selected mechanism (post-unlock)"
    frame = table[(table["family"] == "XJTU-frozen") &
                  (table["method"] == method)].copy()
    spans = {name: _prefix_span(scale_bundle(get_xjtu_dataset(name), factor))
             for name in TARGET_NAMES}
    frame["prefix_span"] = frame["target"].map(spans)
    frame["information_sufficient"] = frame["prefix_span"] >= threshold
    per_target = (frame.groupby("target")
                  .agg(prefix_span=("prefix_span", "first"),
                       accepted=("information_sufficient", "first"),
                       R2=("R2", "mean"), R2_sd=("R2", "std"),
                       normalized_RMSE=("normalized_RMSE", "mean"))
                  .reset_index())
    accepted = per_target[per_target["accepted"]]
    summary = pd.DataFrame([{
        "status": "post-unlock exploratory; requires a new frozen cohort",
        "validation_median_prefix_span_threshold": threshold,
        "n_targets": len(per_target), "n_accepted": len(accepted),
        "selection_coverage": len(accepted) / len(per_target),
        "selective_R2_mean": float(accepted["R2"].mean()),
        "selective_normalized_RMSE_mean": float(
            accepted["normalized_RMSE"].mean()),
    }])
    output = os.path.join(C.TAB_DIR, "T26_xjtu_selective_risk.xlsx")
    with pd.ExcelWriter(output) as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        per_target.to_excel(writer, sheet_name="per_target", index=False)
        frame.to_excel(writer, sheet_name="per_seed", index=False)
    print(summary.to_string(index=False))
    print(per_target.to_string(index=False))
    print("saved:", output)


if __name__ == "__main__":
    main()
