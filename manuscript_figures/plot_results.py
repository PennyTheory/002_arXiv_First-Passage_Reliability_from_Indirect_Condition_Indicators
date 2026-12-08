from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("TCR_RESULTS_DIR", ROOT / "track_b_threshold_coordinate" / "06_results")) / "raw_rows.jsonl"
OUT = ROOT / "manuscript_figures"


def read_decisive():
    e1 = {}
    e2 = defaultdict(list)
    e3 = defaultdict(list)
    e5 = []
    with RESULTS.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            experiment = row["experiment"]
            if experiment == "E1":
                key = row["threshold_semantics"]
                e1.setdefault(key, {})[row["physical_unit"]] = row
            elif experiment == "E2" and row["scenario"] in {"KM_CURVE", "KM_CONDITION"}:
                e2[(row["domain"], row["scenario"], row["condition"])].append(row)
            elif experiment == "E3" and row["scenario"] == "WIENER_CONDITION":
                e3[(row["domain"], row["condition"])].append(row)
            elif experiment == "E5" and row["scenario"] != "INVALID_SEMANTICS":
                e5.append(row)
    return e1, e2, e3, e5


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    e1, e2, e3, e5 = read_decisive()
    colors = {"SNL_NMC": "#1b4f72", "SNL_NCA": "#7d3c98", "SNL_LFP": "#117864"}

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    labels = ["LATENT_EQUIVARIANT", "OBSERVED_OPERATIONAL", "PHYSICAL_PROXY"]
    x = list(range(len(labels)))
    for i, label in enumerate(labels):
        rows = list(e1[label].values())
        if label == "PHYSICAL_PROXY":
            mismatch = [any(bool(v) != bool(row["failed"]) for v in (row["coordinate_failures"] or [])) for row in rows]
        else:
            mismatch = [bool(row["pathwise_mismatch"] or 0) for row in rows]
        rate = sum(mismatch) / len(mismatch)
        ax.bar(i, rate, color="#d35400", width=.55)
        ax.text(i, rate + .02, f"{rate:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x, ["latent\nequivariant", "observed\noperational", "physical\nproxy"])
    ax.set_ylabel("Event-disagreement fraction")
    ax.set_ylim(0, 0.62)
    ax.set_title("E1: orbit-equivalent events versus a fixed physical proxy")
    fig.tight_layout(); fig.savefig(OUT / "Figure_1_E1_routes.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for dataset in colors:
        key = (dataset, "KM_CURVE", "MIXTURE_ELIGIBLE")
        points = sorted(e2[key], key=lambda r: r["horizon"])
        if not points: continue
        t = [r["horizon"] for r in points]; s = [r["survival"] for r in points]
        lo = [r["lower"] for r in points]; hi = [r["upper"] for r in points]
        ax.step(t, s, where="post", color=colors[dataset], label=dataset)
        ax.fill_between(t, lo, hi, step="post", color=colors[dataset], alpha=.16)
    ax.axhline(0.1, color="#b03a2e", linestyle="--", linewidth=1, label="survival=0.10")
    ax.set_xlabel("Cycle index (observed operational event)"); ax.set_ylabel("Reliability")
    ax.set_ylim(-.02, 1.02); ax.set_title("E2: observed capacity-ratio reliability envelopes")
    ax.legend(frameon=False, ncol=2); fig.tight_layout(); fig.savefig(OUT / "Figure_2_E2_envelopes.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), sharey=True)
    for ax, dataset in zip(axes, colors):
        km = sorted(e2[(dataset, "KM_CURVE", "MIXTURE_ELIGIBLE")], key=lambda r: r["horizon"])
        model = sorted([r for (d, _), rs in e3.items() if d == dataset for r in rs], key=lambda r: r["horizon"])
        if km:
            ax.step([r["horizon"] for r in km], [r["survival"] for r in km], where="post", color="#222222", label="E2 KM")
            ax.fill_between([r["horizon"] for r in km], [r["lower"] for r in km], [r["upper"] for r in km], step="post", color="#999999", alpha=.25)
        if model:
            # Show the condition-aware comparator as a point curve at the same horizons.
            ax.plot([r["horizon"] for r in model], [r["survival"] for r in model], color=colors[dataset], linewidth=1.7, label="E3 Wiener")
        ax.set_title(dataset); ax.set_xlabel("Cycle")
    axes[0].set_ylabel("Reliability"); axes[0].set_ylim(-.02, 1.02)
    axes[-1].legend(frameon=False, fontsize=8); fig.suptitle("E2 versus E3: observed event and model-conditional comparator")
    fig.tight_layout(); fig.savefig(OUT / "Figure_3_E2_E3_comparison.png", dpi=180); plt.close(fig)

    counts = Counter()
    for row in e5:
        counts[(row["diagnosis"], row["action"])] += 1
    labels = ["CERTIFIABLE", "ASSET_STOP", "OBSERVABILITY_STOP", "DESIGN_STOP", "MODEL_STOP"]
    display_labels = ["CERTIFIABLE", "ASSET\nSTOP", "OBSERVABILITY\nSTOP", "DESIGN\nSTOP", "MODEL\nSTOP"]
    actions = ["CONTINUE", "DERATE", "STOP", "REFUSE"]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    bottom = [0] * len(labels)
    cmap = {"CONTINUE": "#1e8449", "DERATE": "#d68910", "STOP": "#922b21", "REFUSE": "#566573"}
    for action in actions:
        values = [counts[(label, action)] for label in labels]
        ax.bar(range(len(labels)), values, bottom=bottom, label=action, color=cmap[action])
        bottom = [a + b for a, b in zip(bottom, values)]
    ax.set_xticks(range(len(labels)), display_labels)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylabel("Resource-frontier rows"); ax.set_title("E5: vector evidence diagnoses and reachable actions")
    ax.legend(frameon=False, ncol=4); fig.tight_layout(); fig.savefig(OUT / "Figure_4_E5_frontier.png", dpi=180); plt.close(fig)

    (OUT / "FIGURE_CATALOG.md").write_text(
        "# Figure Catalog\n\n"
        "Figure 1. E1 event-disagreement fractions across 240,000 physical-unit/semantics rows. Latent-equivariant and observed-operational events are pathwise invariant; the fixed physical proxy disagrees for a nonzero fraction.\n\n"
        "Figure 2. E2 Kaplan-Meier observed capacity-ratio reliability envelopes. Shading is Greenwood log-log finite-cell uncertainty; no physical-failure interpretation.\n\n"
        "Figure 3. E2 observed-event curves and E3 condition-aware nonlinear Wiener model-conditional curves.\n\n"
        "Figure 4. E5 vector resource frontier diagnoses and actual certificate actions.\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
