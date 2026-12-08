from __future__ import annotations

from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUTPUT_DIR = Path(__file__).resolve().parent

BG = "#F7F9FB"
INK = "#3F4A5A"
MUTED = "#667382"
LINE = "#C7D1DB"
BLUE = "#7FA6C9"
BLUE_BG = "#E8F0F7"
TEAL = "#78AAA5"
TEAL_BG = "#E6F1EF"
GREEN = "#91B58A"
GREEN_BG = "#EDF4EB"
GOLD = "#C2A467"
GOLD_BG = "#F5F0E4"
CORAL = "#C98778"
CORAL_BG = "#F6EAE7"


def setup(width: float, height: float):
    fig, ax = plt.subplots(figsize=(width, height), dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, body, face, edge, *, title_size=10.3,
        body_size=8.5, radius=0.012, align="center", title_frac=0.70,
        body_frac=0.35):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        linewidth=1.2, edgecolor=edge, facecolor=face,
    )
    ax.add_patch(patch)
    tx = x + w / 2 if align == "center" else x + 0.018
    ha = "center" if align == "center" else "left"
    ax.text(tx, y + h * title_frac, title, ha=ha, va="center", color=INK,
            fontsize=title_size, fontweight="semibold")
    ax.text(tx, y + h * body_frac, body, ha=ha, va="center", color=MUTED,
            fontsize=body_size, linespacing=1.25)


def arrow(ax, start, end, *, color=LINE, width=1.4, scale=12):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=scale,
        linewidth=width, color=color, shrinkA=3, shrinkB=3,
        connectionstyle="arc3,rad=0",
    ))


def save(fig, name: str):
    path = OUTPUT_DIR / name
    fig.savefig(path, dpi=300, facecolor=BG, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def threshold_router():
    fig, ax = setup(8.4, 5.4)
    ax.text(0.02, 0.965, "Declare event semantics before estimation",
            color=INK, fontsize=11.4, fontweight="semibold", va="top")
    ax.text(0.02, 0.915,
            "The route is determined by event meaning and the full-fiber projection.",
            color=MUTED, fontsize=8.5, va="top")

    cards = [
        (0.02, "Equivariant\nphysical event", "Threshold transforms\nwith latent coordinate", BLUE_BG, BLUE),
        (0.265, "Observed\noperational event", "Rule is defined directly\non indicator Y", TEAL_BG, TEAL),
        (0.51, "Physical\nproxy", "Observed threshold used\nfor physical damage", GOLD_BG, GOLD),
        (0.755, "Missing / invalid\nsemantics", "No auditable event\nor provenance", CORAL_BG, CORAL),
    ]
    for x, title, body, face, edge in cards:
        box(ax, x, 0.72, 0.225, 0.145, title, body, face, edge,
            title_size=8.0, body_size=7.0, title_frac=0.73, body_frac=0.24)

    # Explicit event-to-route paths make the POINT branch visible rather than
    # leaving all top-level events attached only to the projection heading.
    box(ax, 0.355, 0.535, 0.29, 0.095, "Full-fiber projection check",
        "singleton / bounded / unbounded", GREEN_BG, GREEN,
        title_size=8.3, body_size=7.0, title_frac=0.70, body_frac=0.25)
    arrow(ax, (0.1325, 0.715), (0.34, 0.635), color=BLUE, width=1.6)
    arrow(ax, (0.3775, 0.715), (0.48, 0.635), color=TEAL, width=1.6)
    arrow(ax, (0.6225, 0.715), (0.60, 0.635), color=GOLD, width=1.6)
    arrow(ax, (0.8675, 0.715), (0.86, 0.385), color=CORAL, width=1.6)

    routes = [
        (0.08, "POINT", "singleton projection", BLUE_BG, BLUE),
        (0.39, "SET", "bounded non-singleton", GOLD_BG, GOLD),
        (0.70, "REFUSE", "invalid or unbounded", CORAL_BG, CORAL),
    ]
    for x, title, body, face, edge in routes:
        box(ax, x, 0.33, 0.22, 0.13, title, body, face, edge,
            title_size=10.0, body_size=7.7, title_frac=0.70, body_frac=0.24)

    # Every valid event semantics uses the same projection-valued routing rule.
    # Coordinate type determines which compatibility restrictions enter the
    # fiber, not whether a singleton can route to POINT.
    arrow(ax, (0.41, 0.535), (0.19, 0.465), color=BLUE, width=1.7)
    arrow(ax, (0.50, 0.535), (0.50, 0.465), color=GOLD, width=1.7)
    arrow(ax, (0.59, 0.535), (0.81, 0.465), color=CORAL, width=1.7)
    ax.text(0.28, 0.49, "singleton", color=BLUE, fontsize=7.2, ha="center")
    ax.text(0.50, 0.49, "bounded non-singleton", color=GOLD, fontsize=6.4, ha="center")
    ax.text(0.72, 0.49, "invalid / unbounded", color=CORAL, fontsize=6.4, ha="center")

    arrow(ax, (0.19, 0.325), (0.19, 0.20), color=BLUE)
    arrow(ax, (0.50, 0.325), (0.50, 0.20), color=GOLD)
    arrow(ax, (0.81, 0.325), (0.81, 0.20), color=CORAL)
    box(ax, 0.08, 0.04, 0.53, 0.14, "Action interface",
        "risk interval + scenario bound + margin\nCONTINUE / DERATE / STOP",
        GREEN_BG, GREEN, title_size=9.3, body_size=7.7)
    box(ax, 0.70, 0.04, 0.22, 0.14, "Fail closed",
        "REFUSE with\ndiagnostic",
        CORAL_BG, CORAL, title_size=9.3, body_size=7.5)
    save(fig, "threshold_coordinate_router.png")


def controlled_audit_workflow():
    fig, ax = setup(8.0, 3.9)
    ax.text(0.02, 0.955, "Role-separated controlled audit sequence",
            color=INK, fontsize=12.0, fontweight="semibold", va="top")
    ax.text(0.02, 0.90,
            "Each stage fixes its output before the next stage consumes it; suffix truth remains scoring-only.",
            color=MUTED, fontsize=8.9, va="top")

    stages = [
        ("1", "Structural witnesses", "Graph, scale, and\ncomponent-shift witnesses", BLUE_BG, BLUE),
        ("2", "Observation-only fit", "Certificate fields and routes\non the 8/2/9/6 split", TEAL_BG, TEAL),
        ("3", "Estimand audit", "Eight requests per target;\ncontrolled oracle; 47 units", GREEN_BG, GREEN),
        ("4", "Sharpness control", "Projection width versus\ncomplete-path coverage", GOLD_BG, GOLD),
        ("5", "Adaptive calibration", "Prefix-only adaptation,\nknee scenarios, nested CV+", BLUE_BG, BLUE),
        ("6", "Role-separated audit", "Disjoint set/gate/evaluation\nroles and held-unit utility", CORAL_BG, CORAL),
    ]
    positions = [(0.03, 0.53), (0.35, 0.53), (0.67, 0.53),
                 (0.67, 0.16), (0.35, 0.16), (0.03, 0.16)]
    for (num, title, body, face, edge), (x, y) in zip(stages, positions):
        box(ax, x, y, 0.27, 0.22, f"{num}  {title}", body, face, edge,
            title_size=8.0, body_size=8.0)
    arrow(ax, (0.30, 0.64), (0.35, 0.64), color=LINE)
    arrow(ax, (0.62, 0.64), (0.67, 0.64), color=LINE)
    arrow(ax, (0.805, 0.525), (0.805, 0.385), color=LINE)
    arrow(ax, (0.67, 0.27), (0.62, 0.27), color=LINE)
    arrow(ax, (0.35, 0.27), (0.30, 0.27), color=LINE)
    save(fig, "controlled_audit_workflow.png")


def cross_domain_map():
    fig, ax = setup(8.8, 5.0)
    ax.text(0.02, 0.965, "Cross-domain evidence: positive result, boundary, and licensed output",
            color=INK, fontsize=10.6, fontweight="semibold", va="top")
    ax.text(0.02, 0.91,
            "The common object is the request; each domain supplies a different identification test.",
            color=MUTED, fontsize=8.9, va="top")

    ax.text(0.025, 0.84, "DOMAIN", color=MUTED, fontsize=8.0, fontweight="semibold")
    ax.text(0.20, 0.84, "POSITIVE EVIDENCE", color=MUTED, fontsize=8.0, fontweight="semibold")
    ax.text(0.49, 0.84, "BOUNDARY REVEALED", color=MUTED, fontsize=8.0, fontweight="semibold")
    ax.text(0.79, 0.84, "LICENSED OUTPUT", color=MUTED, fontsize=8.0, fontweight="semibold")

    lanes = [
        ("Tool wear", "Short-prefix\nrate/scale correction", "No universal model gain;\none utility target", "Calibrated\nPOINT or SET", BLUE_BG, BLUE),
        ("Bearings", "Bounded positive-rate\nenvelopes", "Negative transfer;\nno routing gain", "SET or\nREFUSE", TEAL_BG, TEAL),
        ("Reaction--diffusion", "Invariant same-protocol Y;\nbridge intervention", "Latent aliases;\nfinite-unit calibration", "Estimand-specific\nPOINT / SET / REFUSE", GREEN_BG, GREEN),
        ("Batteries", "Peer-supported observed-Y\nroute lowers selective risk", "Out-of-support transfer;\ndisconnected reference graph", "Observed-Y\nPOINT/SET; reference SET", GOLD_BG, GOLD),
    ]
    ys = [0.66, 0.49, 0.32, 0.15]
    for (domain, positive, boundary, output, face, edge), y in zip(lanes, ys):
        band = FancyBboxPatch((0.015, y - 0.055), 0.97, 0.13,
                              boxstyle="round,pad=0.006,rounding_size=0.01",
                              facecolor=face, edgecolor=edge, linewidth=1.0)
        ax.add_patch(band)
        ax.text(0.03, y + 0.01, fill(domain, 18), color=INK, fontsize=9.2,
                fontweight="semibold", va="center")
        ax.text(0.20, y + 0.01, positive, color=INK, fontsize=8.1,
                va="center", linespacing=1.25)
        ax.text(0.49, y + 0.01, boundary, color=INK, fontsize=8.1,
                va="center", linespacing=1.25)
        ax.text(0.75, y + 0.01, output, color=INK, fontsize=7.0,
                va="center", linespacing=1.25, fontweight="semibold")
        arrow(ax, (0.445, y + 0.01), (0.475, y + 0.01), color=edge, scale=10)
        arrow(ax, (0.715, y + 0.01), (0.738, y + 0.01), color=edge, scale=10)
    save(fig, "cross_domain_evidence_map.png")


def main():
    threshold_router()
    controlled_audit_workflow()
    cross_domain_map()


if __name__ == "__main__":
    main()
