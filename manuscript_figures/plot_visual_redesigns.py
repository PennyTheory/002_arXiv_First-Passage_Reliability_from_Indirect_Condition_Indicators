"""Publication-style redraws for the active manuscript figures.

The plotting inputs are the already audited result tables and the active E2/E3
result rows. No statistical values are recomputed or changed here; this module
only changes visual encoding and layout.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript_figures"
TRACK_C = ROOT / "track_c_retained_core" / "results"
LEGACY_TABLES = TRACK_C / "tables"
ACTIVE_TABLES = TRACK_C / "tables"
ACTIVE_FIGURES = TRACK_C / "figures"

BG = "#F7F9FB"
INK = "#435466"
MUTED = "#71808E"
GRID = "#DCE4EA"
BLUE = "#4F86A8"
TEAL = "#4A9B96"
GREEN = "#7FAE82"
GOLD = "#C8A45D"
CORAL = "#C87F70"
PALETTE = ["#4F86A8", "#C87F70", "#4A9B96", "#B38AAE"]


def style():
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": "#AAB8C3",
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save(fig: plt.Figure, name: str):
    fig.savefig(OUT / name, dpi=420, bbox_inches="tight", facecolor=BG,
                pad_inches=0.08)
    plt.close(fig)


def redraw_figure3():
    phm = pd.read_excel(LEGACY_TABLES / "T16_phm_causal_validation_selected.xlsx", "summary")
    all_cases = pd.read_excel(LEGACY_TABLES / "T14_causal_prefix_multiseed.xlsx", "summary")
    specs = [
        ("PHM2010", phm, [
            ("DRIFT-validation-selected", "DRIFT"),
            ("PCHIP extrapolation", "PCHIP"),
            ("Recent positive-rate extrapolation", "Recent-rate"),
            ("Linear-time extrapolation", "Linear-time"),
        ]),
        ("FEMTO", all_cases[all_cases.family == "FEMTO"], [
            ("Anchor-adaptive positive transport", "Anchor-adaptive"),
            ("DRIFT-positive-transport", "DRIFT transport"),
            ("Ridge-positive-transport", "Ridge transport"),
            ("Hold-last", "Hold-last"),
        ]),
        ("Diffusion--reaction", all_cases[all_cases.family == "Diffusion-reaction"], [
            ("DRIFT-positive-transport", "DRIFT transport"),
            ("Recent positive-rate extrapolation", "Recent-rate"),
            ("PCHIP extrapolation", "PCHIP"),
            ("Ridge-positive-transport", "Ridge transport"),
        ]),
    ]
    floor = -1.30
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.3), sharex=True, sharey=True)
    for panel, (ax, (title, data, methods)) in enumerate(zip(axes, specs)):
        for j, (method, label) in enumerate(methods):
            part = data[data.method == method].sort_values("prefix_fraction")
            if part.empty:
                continue
            x = 100 * part.prefix_fraction.to_numpy(float)
            y = part.R2_mean.to_numpy(float)
            sd = part.R2_sd.to_numpy(float)
            primary = j == 0
            color = PALETTE[j]
            visible = np.where(y >= floor, y, np.nan)
            ax.plot(x, visible, color=color, lw=2.25 if primary else 1.15,
                    marker="o" if primary else None, ms=4.2,
                    linestyle=["-", "--", "-.", ":"][j],
                    alpha=0.96 if primary else 0.72, label=label,
                    zorder=3 if primary else 2)
            below = y < floor
            if np.any(below):
                ax.scatter(x[below], np.full(np.sum(below), floor), marker="v",
                           s=22 if primary else 16, facecolor=color,
                           edgecolor=BG, linewidth=0.45, alpha=0.82,
                           clip_on=False, zorder=4)
            if primary:
                ax.fill_between(x, np.maximum(y - sd, floor), y + sd,
                                where=y >= floor, color=color, alpha=0.13,
                                linewidth=0, zorder=1)
        ax.axhline(0, color="#A8B4BE", lw=0.8)
        ax.grid(axis="y", color=GRID, lw=0.65)
        ax.set_title(f"{chr(65 + panel)}  {title}", loc="left", pad=7,
                     fontweight="semibold")
        ax.set_ylim(-1.35, 1.05)
        ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        if panel == 2:
            ax.set_xlabel("Observed prefix (%)")
        ax.set_ylabel("Suffix $R^2$")
    axes[-1].set_xticks([5, 10, 20, 30, 40])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.005), handlelength=2.2, columnspacing=1.3)
    fig.suptitle("Causal prefix efficiency across audited domains", y=1.015,
                 color=INK, fontsize=11.2, fontweight="semibold")
    fig.text(0.985, 0.085, "▼  value below display range", ha="right",
             color=MUTED, fontsize=7.5)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.93, bottom=0.10,
                        hspace=0.38)
    save(fig, "causal_prefix_efficiency.png")


def _recolor_legacy_panel(arr: np.ndarray) -> np.ndarray:
    """Move the legacy black/blue palette into the active restrained palette."""
    out = arr.copy()
    rgb = out[:, :, :3].astype(int)
    dark = np.max(rgb, axis=2) < 85
    out[dark, :3] = np.array([67, 84, 100], dtype=np.uint8)
    blue_mask = (rgb[:, :, 2] > rgb[:, :, 0] + 35) & (rgb[:, :, 1] > rgb[:, :, 0] + 20)
    out[blue_mask, :3] = np.array([79, 134, 168], dtype=np.uint8)
    coral_mask = (rgb[:, :, 0] > 190) & (rgb[:, :, 1] > 70) & (rgb[:, :, 1] < 160)
    out[coral_mask, :3] = np.array([200, 127, 112], dtype=np.uint8)
    return out


def redraw_figure4():
    """Recolor the audited envelope geometry with the active journal palette."""
    source = Image.open(ACTIVE_FIGURES / "F36_identified_envelopes.png").convert("RGBA")
    out = np.asarray(source).copy()
    rgb = out[:, :, :3].astype(int)

    # Preserve the original raster geometry while replacing the legacy palette.
    near_white = np.min(rgb, axis=2) > 248
    dark = np.max(rgb, axis=2) < 95
    anchor = (rgb[:, :, 0] > 105) & (rgb[:, :, 0] > 1.45 * rgb[:, :, 1]) & (
        rgb[:, :, 0] > 1.35 * rgb[:, :, 2]
    )
    calibrated = (rgb[:, :, 0] > rgb[:, :, 1] + 5) & (
        rgb[:, :, 1] > rgb[:, :, 2] + 5
    ) & (rgb[:, :, 2] > 125) & ~anchor
    identified = (rgb[:, :, 1] > rgb[:, :, 0] + 3) & (
        rgb[:, :, 1] > rgb[:, :, 2] + 5
    ) & (rgb[:, :, 0] > 90)

    out[near_white, :3] = np.array([247, 249, 251], dtype=np.uint8)
    out[dark, :3] = np.array([67, 84, 100], dtype=np.uint8)
    out[anchor, :3] = np.array([190, 111, 101], dtype=np.uint8)

    # Retain antialiasing and overlap strength by blending according to the
    # original distance from white rather than applying flat replacement fills.
    for mask, target in [
        (calibrated, np.array([112, 150, 177])),
        (identified, np.array([91, 151, 144])),
    ]:
        strength = np.clip((255 - np.min(rgb, axis=2)) / 130.0, 0.18, 0.82)
        mixed = 255 - strength[:, :, None] * (255 - target[None, None, :])
        out[mask, :3] = mixed[mask].astype(np.uint8)

    Image.fromarray(out).save(OUT / "identified_envelopes.png")


def _canvas_panel(fig: plt.Figure, target_height: int) -> Image.Image:
    fig.canvas.draw()
    panel = Image.frombuffer(
        "RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba(),
        "raw", "RGBA", 0, 1,
    )
    width = round(panel.width * target_height / panel.height)
    return panel.resize((width, target_height), Image.Resampling.LANCZOS)


def _rmse_matrix() -> np.ndarray:
    data = pd.read_excel(ACTIVE_TABLES / "T51_end_to_end_joint_recovery.xlsx", "factor_summary")
    rows = []
    for connected, anchored in [(False, False), (False, True), (True, False), (True, True)]:
        values = []
        for quadratic in [False, True]:
            match = data[
                (data.connected == connected)
                & (data.scale_anchored == anchored)
                & (data.correct_quadratic_bridge == quadratic)
                & (~data.distributed_bridge_anchor)
            ]
            if len(match) != 1:
                raise ValueError("Figure 5 RMSE panel requires one row per registered cell")
            values.append(float(match.iloc[0].mean_latent_RMSE_after_legal_alignment))
        rows.append(values)
    return np.asarray(rows)


def redraw_figure5():
    # Rebuild from the fixed audited source so repeated runs are idempotent.
    source = Image.open(ACTIVE_FIGURES / "F40_end_to_end_latent_recovery.png").convert("RGBA")
    height = source.height
    panel_a = source.crop((0, 0, 2250, height))
    panel_a = Image.fromarray(_recolor_legacy_panel(np.asarray(panel_a)))

    values = _rmse_matrix()
    heatmap = LinearSegmentedColormap.from_list(
        "rmse_journal", ["#EFF4F6", "#B9D2CF", "#75AAA4", "#416F8B"]
    )
    norm = Normalize(vmin=0.05, vmax=0.28)
    fig_b, ax_b = plt.subplots(figsize=(4.15, 2.9), dpi=320)
    fig_b.patch.set_facecolor(BG); ax_b.set_facecolor(BG)
    image_b = ax_b.imshow(values, cmap=heatmap, norm=norm, aspect="auto")
    ax_b.set_xticks([0, 1], ["affine", "quadratic"])
    ax_b.set_yticks(range(4), ["disc., free", "disc., anch.", "conn., free", "conn., anch."])
    ax_b.set_title("B  Legal-gauge latent RMSE", loc="left", pad=7,
                   color=INK, fontweight="semibold")
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            ax_b.text(col, row, f"{value:.2f}", ha="center", va="center",
                      color="white" if value >= 0.18 else INK,
                      fontweight="semibold" if value >= 0.18 else "normal")
    colorbar = fig_b.colorbar(image_b, ax=ax_b, fraction=0.055, pad=0.035)
    colorbar.set_ticks([0.06, 0.12, 0.18, 0.23, 0.28])
    colorbar.ax.tick_params(labelsize=7.4, colors=INK)
    colorbar.outline.set_edgecolor("#AAB8C3")
    ax_b.tick_params(colors=INK)
    for spine in ax_b.spines.values():
        spine.set_visible(False)
    fig_b.subplots_adjust(left=0.25, right=0.91, top=0.84, bottom=0.16)
    panel_b = _canvas_panel(fig_b, height)
    plt.close(fig_b)

    data = pd.read_excel(ACTIVE_TABLES / "T51_end_to_end_joint_recovery.xlsx", "protocol_effects")
    key = "connected__distributed_bridge_anchor__quadratic_fixed"
    data = data[data.configuration == key].sort_values("protocol")
    fig_c, ax = plt.subplots(figsize=(3.55, 2.9), dpi=320)
    fig_c.patch.set_facecolor(BG); ax.set_facecolor(BG)
    y = np.arange(len(data))
    truth = data.truth.to_numpy(float)
    estimate = data.legally_aligned_estimate.to_numpy(float)
    for yi, a, b in zip(y, truth, estimate):
        ax.plot([a, b], [yi, yi], color="#B8C4CC", lw=1.4, zorder=1)
    ax.scatter(truth, y, s=34, color=TEAL, label="truth", zorder=3)
    ax.scatter(estimate, y, s=34, color=CORAL, marker="D", label="estimate", zorder=3)
    ax.axvline(0, color="#B8C4CC", lw=0.75)
    ax.set_yticks(y, [f"p{int(v)}" for v in data.protocol])
    ax.set_xlabel("Protocol effect")
    ax.set_title("C  Paired protocol-effect agreement", loc="left", pad=7,
                 color=INK, fontweight="semibold")
    ax.set_xlim(min(truth.min(), estimate.min()) - 0.035,
                max(truth.max(), estimate.max()) + 0.035)
    ax.grid(axis="x", color=GRID, lw=0.65)
    ax.legend(frameon=False, loc="lower right")
    fig_c.subplots_adjust(left=0.18, right=0.98, top=0.84, bottom=0.18)
    panel_c = _canvas_panel(fig_c, height)
    plt.close(fig_c)

    canvas = Image.new(
        "RGBA", (panel_a.width + panel_b.width + panel_c.width, height),
        (247, 249, 251, 255),
    )
    canvas.paste(panel_a, (0, 0), panel_a)
    canvas.paste(panel_b, (panel_a.width, 0), panel_b)
    canvas.paste(panel_c, (panel_a.width + panel_b.width, 0), panel_c)
    canvas.save(OUT / "end_to_end_latent_recovery.png")


def _read_rows():
    rows = []
    with (Path(os.environ.get("TCR_RESULTS_DIR", ROOT / "track_b_threshold_coordinate" / "06_results")) / "raw_rows.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return rows


def _e2_curve(rows, domain):
    return sorted([
        r for r in rows if r.get("experiment") == "E2"
        and r.get("scenario") == "KM_CURVE"
        and r.get("domain") == domain
        and r.get("condition") == "MIXTURE_ELIGIBLE"
    ], key=lambda r: r["horizon"])


def redraw_figure13():
    rows = _read_rows()
    domains = [("SNL_NMC", "NMC", BLUE), ("SNL_NCA", "NCA", CORAL),
               ("SNL_LFP", "LFP", TEAL)]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.45), sharey=True)
    for ax, (domain, label, color) in zip(axes, domains):
        curve = _e2_curve(rows, domain)
        if not curve:
            continue
        t = np.array([r["horizon"] for r in curve], float)
        s = np.array([r["survival"] for r in curve], float)
        lo = np.array([r["lower"] for r in curve], float)
        hi = np.array([r["upper"] for r in curve], float)
        ax.fill_between(t, lo, hi, step="post", color=color, alpha=0.16,
                        linewidth=0)
        ax.step(t, s, where="post", color=color, lw=2.2)
        ax.scatter(t, s, color=color, s=12, zorder=3)
        ax.axhline(0.10, color=CORAL, ls=(0, (3, 2)), lw=1.0)
        ax.set_title(label, loc="left", fontweight="semibold")
        ax.set_xlabel("Cycle index")
        ax.grid(axis="y", color=GRID, lw=0.65)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("Observed-event reliability")
    fig.suptitle("Observed capacity-ratio reliability by archive", y=1.01,
                 color=INK, fontsize=11.0, fontweight="semibold")
    fig.text(0.5, -0.01, "Shaded bands: finite-cell Greenwood envelope; dashed line: registered 0.10 risk reference",
             ha="center", color=MUTED, fontsize=8.0)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.84, bottom=0.19, wspace=0.16)
    save(fig, "Figure_2_E2_envelopes.png")


def _e3_curve(rows, domain):
    return sorted([
        r for r in rows if r.get("experiment") == "E3"
        and r.get("scenario") == "WIENER_CONDITION"
        and r.get("domain") == domain
    ], key=lambda r: r["horizon"])


def redraw_figure14():
    rows = _read_rows()
    domains = [("SNL_NMC", "NMC", BLUE), ("SNL_NCA", "NCA", CORAL),
               ("SNL_LFP", "LFP", TEAL)]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.2), sharey=True)
    for ax, (domain, label, color) in zip(axes, domains):
        km = _e2_curve(rows, domain)
        model = _e3_curve(rows, domain)
        if km:
            t = np.array([r["horizon"] for r in km], float)
            s = np.array([r["survival"] for r in km], float)
            lo = np.array([r["lower"] for r in km], float)
            hi = np.array([r["upper"] for r in km], float)
            ax.fill_between(t, lo, hi, step="post", color="#C6D0D8", alpha=0.38,
                            linewidth=0, label="E2 envelope")
            ax.step(t, s, where="post", color=INK, lw=1.8, label="E2 observed")
        if model:
            t = np.array([r["horizon"] for r in model], float)
            s = np.array([r["survival"] for r in model], float)
            # Repeated horizons belong to different condition-specific fits.
            # Points preserve every value without implying a temporal path.
            ax.scatter(t, s, color=color, s=22, alpha=0.88,
                       label="E3 Wiener comparator points", zorder=4)
        ax.axhline(0.10, color=CORAL, ls=(0, (3, 2)), lw=0.9)
        ax.set_title(f"{chr(65 + domains.index((domain, label, color)))}  {label}",
                     loc="left", fontweight="semibold")
        ax.set_xlabel("Cycle index")
        ax.grid(axis="y", color=GRID, lw=0.65)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("Observed-event reliability")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False,
               bbox_to_anchor=(0.98, 0.995), ncol=3)
    fig.suptitle("Observed-event envelope versus condition-aware comparator",
                 y=1.02, color=INK, fontsize=11.0, fontweight="semibold")
    fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.08, hspace=0.40)
    save(fig, "Figure_3_E2_E3_comparison.png")


def main():
    style()
    redraw_figure3()
    redraw_figure4()
    redraw_figure5()
    redraw_figure13()
    redraw_figure14()


if __name__ == "__main__":
    main()
