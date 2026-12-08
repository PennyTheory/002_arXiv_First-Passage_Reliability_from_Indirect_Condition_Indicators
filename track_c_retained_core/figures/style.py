"""
Top-journal figure style utilities.

Design goals: single-panel figures, no overlapping text, colour-blind-safe
palette, 600 dpi, vector-friendly. Every figure is saved as PNG and its backing
data is written to an Excel sheet via `save_fig` / `dump_excel`.
"""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config as C

# Colour-blind-safe palette (Okabe-Ito) + condition mapping
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
           "#E69F00", "#56B4E9", "#F0E442", "#000000"]
COND_COLOR = {"c1": "#0072B2", "c4": "#D55E00", "c6": "#009E73"}
STAGE_COLOR = {0: "#56B4E9", 1: "#E69F00", 2: "#D55E00"}
STAGE_NAME = {0: "Run-in", 1: "Steady", 2: "Severe"}


def set_style():
    plt.rcParams.update({
        "figure.figsize": (6.0, 4.2),
        "figure.dpi": 120,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "lines.markersize": 5,
        "mathtext.default": "regular",
    })


def new_ax(figsize=(6.0, 4.2)):
    set_style()
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def save_fig(fig, name: str, data: dict | None = None):
    """Save figure PNG + (optionally) an Excel workbook of the plotted data.

    `data` maps sheet_name -> DataFrame.
    """
    png = os.path.join(C.FIG_DIR, f"{name}.png")
    fig.savefig(png)
    plt.close(fig)
    if data is not None:
        dump_excel(name, data)
    return png


def dump_excel(name: str, data: dict):
    xlsx = os.path.join(C.TAB_DIR, f"{name}.xlsx")
    with pd.ExcelWriter(xlsx) as xw:
        for sheet, df in data.items():
            df.to_excel(xw, sheet_name=sheet[:31], index=False)
    return xlsx
