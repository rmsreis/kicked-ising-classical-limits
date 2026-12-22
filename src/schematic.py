"""Figure: how the exact values are built, what a convergence test can miss,
and the three method families at one point (T = 10, theta_h = 7 pi/32).

Panels (a) and (b) are drawings; (c) plots stored results minus the exact value.

Usage: python src/schematic.py   (writes results/figures/schematic.pdf and .png)
"""
from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

import figstyle
from figstyle import BAND, CAP, INK, MARKER, MUTED, NETWORK, THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EPS, T, K = 0.02, 10, 7
STATE_FILL, STATE_EDGE, OPERATOR_FILL = "#e4e9ef", "#5d6b7a", "#f8ddd0"

figstyle.use_style()


def load():
    """Estimate minus exact at (T, K) for caps, thresholds and bond dimensions."""
    with open(RES / "exact_reference_q62.csv") as f:
        exact = next(float(r["expval"]) for r in csv.DictReader(f) if int(r["T"]) == T and int(r["k"]) == K)
    k_of = lambda th: round(th * 32 / math.pi)
    caps = sorted((r["budget_terms"], r["expval"][T] - exact)
                  for r in json.loads((RES / "pauli_norm_T10_q62.json").read_text()) if k_of(r["theta_h"]) == K)
    spd = sorted(((r["threshold"], r["expval"] - exact)
                  for r in json.loads((RES / "spd_external_q62.json").read_text()) if r["T"] == T and r["k"] == K),
                 reverse=True)
    net = sorted((r["chi"], r["expval"] - exact)
                 for r in json.loads((RES / "bp_tn_q62.json").read_text()) if r["T"] == T and r["k"] == K)
    return caps, spd, net


def panel_split(ax):
    ax.set_xlim(-1.02, 1.3); ax.set_ylim(-0.2, 1.2); ax.axis("off")
    cut = 0.60
    w = 0.95 * (1 - cut)
    ax.add_patch(Polygon([(-0.95, 0), (0.95, 0), (w, cut), (-w, cut)], fc=STATE_FILL, ec=STATE_EDGE, lw=0.8))
    ax.add_patch(Polygon([(-w, cut), (w, cut), (0.0, 1.0)], fc=OPERATOR_FILL, ec=CAP, lw=0.8))
    ax.plot([-0.75, 0.75], [cut, cut], color=INK, lw=0.8, ls=(0, (3, 2)))
    ax.plot(0, 1.0, "o", color=INK, ms=4)
    ax.text(0, 1.06, r"$Z_{62}$", ha="center", va="bottom")
    ax.text(0, 0.70, r"$O_h$", ha="center", va="center")
    ax.text(0, 0.28, r"$|\phi_s\rangle$", ha="center", va="center")
    ax.text(0, -0.05, r"$|0\cdots0\rangle$", ha="center", va="top")
    for y0, y1, lab in ((0.02, cut - 0.02, "$s$ steps"), (cut + 0.02, 0.98, "$h$ steps")):
        ax.annotate("", (1.06, y0), (1.06, y1), arrowprops=dict(arrowstyle="<->", lw=0.6, color=MUTED, shrinkA=0, shrinkB=0))
        ax.text(1.20, (y0 + y1) / 2, lab, rotation=90, rotation_mode="anchor", ha="center", va="top", color=MUTED)


def panel_test(ax):
    ax.set_xlim(0, 1); ax.set_ylim(-0.22, 1.02); ax.axis("off")
    xe, e = 0.27, 0.17
    x1, x2 = 0.63, 0.75
    ax.add_patch(Polygon([(xe - e, 0.22), (xe + e, 0.22), (xe + e, 0.74), (xe - e, 0.74)], fc=BAND, ec="none"))
    ax.plot([xe, xe], [0.22, 0.74], color=INK, lw=1)
    ax.plot([0.02, 0.98], [0.48, 0.48], color=MUTED, lw=0.6)
    ax.plot([x1, x2], [0.48, 0.48], "o", color=INK, ms=5, mec="white", mew=0.8, zorder=3)
    ax.text(xe, 0.77, "exact", ha="center", va="bottom")
    ax.text(xe, 0.19, r"$\pm\varepsilon$", ha="center", va="top", color=MUTED)
    ax.text(x1 - 0.005, 0.40, "run 1", ha="right", va="top")
    ax.text(x2 + 0.005, 0.40, "run 2", ha="left", va="top")
    arrow = dict(arrowstyle="<->", lw=0.6, color=INK, shrinkA=0, shrinkB=0)
    ax.annotate("", (x1, 0.60), (x2, 0.60), arrowprops=arrow)
    ax.text((x1 + x2) / 2, 0.66, "convergence test:\naccept", ha="center", va="bottom")
    ax.annotate("", (xe, 0.05), (x2, 0.05), arrowprops=arrow)
    ax.plot([x2, x2], [0.05, 0.28], color=MUTED, lw=0.5, ls=":")
    ax.text((xe + x2) / 2, 0.01, "graded against exact:\nwrong", ha="center", va="top")


def main():
    fig = plt.figure(figsize=(7.0, 2.25))
    ax_a = fig.add_axes([0.005, 0.04, 0.215, 0.88])
    ax_b = fig.add_axes([0.245, 0.04, 0.245, 0.88])
    panel_split(ax_a); panel_test(ax_b)
    caps, spd, net = load()
    axes = [fig.add_axes([x, 0.2, w, 0.66]) for x, w in ((0.575, 0.165), (0.755, 0.11), (0.88, 0.11))]
    specs = [(caps, "Term cap $B$", "Sparse Pauli, cap", CAP), (spd, r"Threshold $\delta$", "Threshold", THRESHOLD),
             (net, r"Bond dim. $\chi$", "Network", NETWORK)]
    for ax, (pts, xlabel, title, color) in zip(axes, specs):
        x, y = zip(*pts)
        ax.axhspan(-EPS, EPS, color=BAND, lw=0)
        ax.axhline(0, color=INK, lw=0.8)
        ax.plot(x, y, "-", marker=MARKER[color], color=color, lw=1.2, ms=4, mec="white", mew=0.5, clip_on=False, zorder=3)
        ax.set_xscale("log", base=2 if pts is net else 10)
        if pts is spd:
            ax.invert_xaxis()
        ax.margins(x=0.12)
        ax.set_ylim(-0.05, 0.16); ax.set_yticks([-0.05, 0, 0.05, 0.10, 0.15])
        ax.set_xlabel(xlabel); ax.xaxis.set_label_coords(0.5, -0.2); ax.set_title(title, pad=4)
        ax.minorticks_off()
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)
    axes[0].set_xticks([1e4, 1e5, 1e6])
    axes[1].set_xticks([1e-3, 1e-4])
    axes[2].set_xticks([16, 32, 64, 128]); axes[2].set_xticklabels(["16", "32", "64", "128"])
    axes[0].set_ylabel("Estimate $-$ exact", labelpad=2)
    for x, lab in ((0.005, "(a)"), (0.245, "(b)"), (0.51, "(c)")):
        figstyle.panel_label(fig, x, 0.95, lab)
    out = RES / "figures"; out.mkdir(exist_ok=True)
    # Panels (a) and (b) are drawings on hidden axes; only the three plots of (c) are compared.
    figstyle.save(fig, out / "schematic", axes=axes, panel_ids=["c1", "c2", "c3"], row_groups=[["c1", "c2", "c3"]],
                  exemptions=[{"panels": ["c1", "c2", "c3"], "checks": ["panel-width"],
                               "reason": "the cap panel shows 16 runs and the other two show four each"}])
    if (ROOT / "report" / "figures").is_dir():
        shutil.copy(out / "schematic.pdf", ROOT / "report" / "figures" / "Figure_schematic.pdf")
    for name, pts in (("caps", caps), ("thresholds", spd), ("network", net)):
        print(name, [(x, round(y, 4)) for x, y in pts])


if __name__ == "__main__":
    main()
