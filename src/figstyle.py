"""Shared style for the paper figures: fonts, colours and export.

One colour and one marker per kind of evidence, the same in every figure:
capped Pauli runs, the coefficient-threshold code, the lost-norm score and the
belief-propagation network.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

CAP, THRESHOLD, LOST_NORM, NETWORK = "#bd4b1d", "#2a6fb5", "#64429c", "#00776b"
MARKER = {CAP: "o", THRESHOLD: "D", LOST_NORM: "s", NETWORK: "^"}
INK, MUTED, BAND, GRID = "#191919", "#666666", "#e6e6e6", "#e8e8e8"
WIDTH_IN = 7.0  # two-column width; the figures are included at close to this size


def use_style():
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.default": "it",
        # 8 pt keeps superscripts and subscripts (0.7 x) above 5 pt after the
        # slight reduction to the text width of either manuscript class.
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def panel_label(fig, x, y, label):
    """Bold panel label at a figure-fraction position, in the manuscripts' '(a)' style."""
    fig.text(x, y, label, fontweight="bold", fontsize=9, ha="left", va="center")


def save(fig, stem, **alignment):
    """Write PDF, SVG and a 600 dpi PNG preview next to each other.

    If the panel-alignment checker is importable (it is not part of this
    repository), the measured axes must pass it before anything is written;
    set FIGURE_QA_DIR to keep its report.
    """
    stem = Path(stem)
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    except ImportError:
        pass
    else:
        qa = os.environ.get("FIGURE_QA_DIR")
        require_matplotlib_panel_alignment(
            fig, json_out=Path(qa) / f"{stem.name}.alignment.json" if qa else None,
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True, **alignment)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
