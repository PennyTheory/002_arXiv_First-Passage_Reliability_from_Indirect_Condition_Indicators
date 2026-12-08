"""Non-selective Bridge-DRIFT identification and cross-fit summary (F38)."""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from figures.style import save_fig, set_style


BRIDGE = "Bridge-DRIFT"
NO_BRIDGE = "Transition-only ablation"
PROTOCOLS = ["LOGO-unseen-protocol", "peer-CV-same-protocol"]
SHORT = {PROTOCOLS[0]: "LOGO", PROTOCOLS[1]: "peer-CV"}
COLORS = {PROTOCOLS[0]: "#0072B2", PROTOCOLS[1]: "#D55E00"}


def main():
    table = os.path.join(C.TAB_DIR, "T48_bridge_drift_postunlock_crossfit.xlsx")
    cells = pd.read_excel(table, sheet_name="cell_metrics")
    pooled = pd.read_excel(table, sheet_name="pooled_summary")
    support = pd.read_excel(table, sheet_name="support_decisions")
    scenarios = pd.read_excel(table, sheet_name="unknown_protocol_sets")
    equal = pd.read_excel(table, sheet_name="equal_cell_summary")

    primary = cells[cells.method == BRIDGE]
    ablation = cells[cells.method == NO_BRIDGE]
    gains = primary.merge(
        ablation, on=["protocol", "fold", "target", "condition"],
        suffixes=("_bridge", "_no_bridge"), validate="one_to_one")
    gains["RMSE_gain_Ah"] = (
        gains["RMSE_Ah_no_bridge"] - gains["RMSE_Ah_bridge"])

    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.5), constrained_layout=True)

    ax = axes[0, 0]
    for protocol in PROTOCOLS:
        values = np.sort(gains.loc[gains.protocol == protocol, "RMSE_gain_Ah"])
        ax.plot(np.arange(1, len(values) + 1), values, marker="o", ms=3.0,
                color=COLORS[protocol], label=SHORT[protocol])
    ax.axhline(0.0, color="#555555", lw=1.0, ls="--")
    ax.set_xlabel("Physical cells, sorted within protocol")
    ax.set_ylabel("RMSE gain over no bridge (Ah)")
    ax.set_title("(a) Observation-bridge gain, all 34 cells")
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    methods = [BRIDGE, "Recent log-capacity rate", "Hold-last capacity", NO_BRIDGE]
    labels = ["Bridge", "Recent rate", "Hold last", "No bridge"]
    x = np.arange(len(methods)); width = 0.36
    for offset, protocol in zip((-width / 2, width / 2), PROTOCOLS):
        frame = pooled[pooled.protocol == protocol].set_index("method")
        values = [float(frame.loc[method, "pooled_R2"]) for method in methods]
        ax.bar(x + offset, values, width=width, color=COLORS[protocol],
               label=SHORT[protocol])
    ax.axhline(0.0, color="#555555", lw=1.0)
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.set_ylabel("Pooled $R^2$")
    ax.set_title("(b) Strong point controls")
    ax.legend(loc="lower left")

    ax = axes[1, 0]
    gate_rows = []
    for protocol in PROTOCOLS:
        frame = support[support.protocol == protocol]
        gate_rows.append({
            "protocol": protocol,
            "marginal": int(frame.marginal_rank_accepted.sum()),
            "observed": int(frame.observed_capacity_accepted.sum()),
            "reference": int(frame.reference_state_accepted.sum()),
        })
    gate = pd.DataFrame(gate_rows)
    x = np.arange(3)
    for offset, protocol in zip((-width / 2, width / 2), PROTOCOLS):
        row = gate[gate.protocol == protocol].iloc[0]
        values = [row.marginal, row.observed, row.reference]
        bars = ax.bar(x + offset, values, width=width, color=COLORS[protocol],
                      label=SHORT[protocol])
        ax.bar_label(bars, fontsize=8, padding=2)
    ax.set_xticks(x, ["Marginal", "Observed\ncapacity", "Reference\nhealth"])
    ax.set_ylim(0, 37)
    ax.set_ylabel("Targets passing gate (of 34)")
    ax.set_title("(c) Identification gates")
    ax.legend(loc="upper right")

    ax = axes[1, 1]
    trade_rows = []
    for protocol in PROTOCOLS:
        row = equal[(equal.protocol == protocol) & (equal.method == BRIDGE)].iloc[0]
        trade_rows.append({"protocol": protocol, "output": "Point interval",
                           "complete_coverage": row.complete_suffix_coverage,
                           "normalized_width": row.mean_normalized_width90})
        scenario = scenarios[scenarios.protocol == protocol]
        trade_rows.append({"protocol": protocol, "output": "Scenario union",
                           "complete_coverage": scenario.complete_suffix_covered.mean(),
                           "normalized_width": scenario.normalized_width90.mean()})
    trade = pd.DataFrame(trade_rows)
    markers = {"Point interval": "o", "Scenario union": "s"}
    for _, row in trade.iterrows():
        ax.scatter(row.normalized_width, row.complete_coverage, s=58,
                   marker=markers[row.output], color=COLORS[row.protocol])
        ax.annotate(f"{SHORT[row.protocol]} {row.output.lower()}",
                    (row.normalized_width, row.complete_coverage),
                    xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.axhline(0.90, color="#555555", lw=1.0, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(3.5, 40)
    ax.set_ylim(0.5, 0.95)
    ax.set_xlabel("Mean width (commissioning-capacity scales, log axis)")
    ax.set_ylabel("Complete-suffix coverage")
    ax.set_title("(d) Safety remains width-limited")

    path = save_fig(fig, "F38_bridge_drift_identification", data={
        "cell_bridge_gains": gains[["protocol", "target", "condition",
                                      "RMSE_gain_Ah"]],
        "pooled_R2": pooled[pooled.method.isin(methods)],
        "support_gates": gate,
        "coverage_width": trade,
    })
    print("saved:", path, flush=True)


if __name__ == "__main__":
    main()
