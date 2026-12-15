"""
Score published results of other groups against the exact reference ladder.

At T = 9 Begusic, Gray and Chan (Sci. Adv. 10, eadk4321, 2024) released
<Z_62> on the same 17 angles from four approximate methods: sparse Pauli
dynamics (SPD) and PEPS, PEPO and mixed-picture (MIX) tensor networks. Their
paper already compares these with their own exact T = 9 values, which agree
with the ladder's to 1.8e-5; the point here is to put the capped Pauli and
MPS tiers of this repository on the same scale.

If results/spd_external_q62.json exists (written by src/spd_external.py,
which runs Begusic's public SPD code at chosen coefficient thresholds), it
is also scored at T = 5 to 10 next to three of the caps.

If results/bp_tn_q62.json exists (written by src/bp_tn.py, a belief-
propagation tensor-network state in the manner of Tindall et al., written
for this repository), it is scored at the same depths.

Usage: python src/external_methods.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import exact_comparison
import exact_dataset

EXTERNAL = Path(__file__).resolve().parents[1] / "results" / "external" / "begusic_gray_chan_2024_methods_T9_q62.csv"
SPD_RUNS = EXTERNAL.parents[1] / "spd_external_q62.json"
BP_RUNS = EXTERNAL.parents[1] / "bp_tn_q62.json"
TOL = 0.02
T = 9


def load_external() -> dict:
    """Return {method: [17 values ordered by angle index]}."""
    with open(EXTERNAL) as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    return {m: [float(r[m]) for r in rows] for m in ("spd", "peps", "pepo", "mix")}


def summarize(values: dict, exact: list) -> tuple[float, int, int]:
    """values: {k: estimate}. Returns (max error, angle index of the maximum, number of angles)."""
    errs = {k: abs(v - exact[k]) for k, v in values.items()}
    worst = max(errs, key=errs.get)
    return errs[worst], worst, len(errs)


if __name__ == "__main__":
    exact = exact_dataset.load()[T]
    rows = []
    for m, vals in load_external().items():
        rows.append((f"{m.upper()} (Begusic, Gray, Chan)", *summarize(dict(enumerate(vals)), exact)))
    pauli, mps = exact_comparison.load_pauli(), exact_comparison.load_mps()
    grid = {round(k * math.pi / 32, 4): k for k in range(17)}
    for b in sorted({b for (_, b, _) in pauli}, reverse=True):
        rows.append((f"Pauli top-B, B={b}", *summarize({k: pauli[(th, b, T)] for th, k in grid.items()}, exact)))
    for c in sorted({c for (_, c, _) in mps}):
        est = {k: mps[(th, c, T)] for th, k in grid.items() if (th, c, T) in mps}
        rows.append((f"MPS {c}", *summarize(est, exact)))
    print(f"T = {T}: maximum |estimate - exact| over the angle grid, tolerance {TOL}")
    for name, err, k, n in sorted(rows, key=lambda r: r[1]):
        flag = "" if err <= TOL else "  exceeds tolerance"
        print(f"{name:<32} {err:.5f} at theta_h = {k}*pi/32 ({n} angles){flag}")

    if SPD_RUNS.exists():
        ladder = exact_dataset.load()
        runs = json.loads(SPD_RUNS.read_text())
        depths = sorted({r["T"] for r in runs})
        print(f"\nSPD code run locally: maximum error over the grid at T = {depths}, "
              "largest final operator count, core-hours")
        for thr in sorted({r["threshold"] for r in runs}, reverse=True):
            sel = [r for r in runs if r["threshold"] == thr]
            cells = []
            for d in depths:
                est = {r["k"]: r["expval"] for r in sel if r["T"] == d}
                err, _, n = summarize(est, ladder[d])
                cells.append(f"{err:.4f}{'*' if err > TOL else ' '}" + ("" if n == 17 else f"({n})"))
            print(f"delta={thr:<8g} {'  '.join(cells)}  {max(r['n_paulis'] for r in sel):.1e}  "
                  f"{sum(r['runtime_s'] for r in sel) / 3600:.2f}")
        for b in (100000, 500000, 1000000):
            cells = []
            for d in depths:
                err, _, _ = summarize({k: pauli[(th, b, d)] for th, k in grid.items()}, ladder[d])
                cells.append(f"{err:.4f}{'*' if err > TOL else ' '}")
            print(f"top-B={b:<8} {'  '.join(cells)}")
        print("* exceeds tolerance")

    if BP_RUNS.exists():
        ladder = exact_dataset.load()
        runs = json.loads(BP_RUNS.read_text())
        depths = [d for d in sorted({r["T"] for r in runs}) if d >= 5]
        print(f"\nBelief-propagation tensor network (src/bp_tn.py): maximum error over the grid at T = {depths}, "
              "core-hours for the grid")
        for chi in sorted({r["chi"] for r in runs}):
            sel = [r for r in runs if r["chi"] == chi]
            cells = []
            for d in depths:
                est = {r["k"]: r["expval"] for r in sel if r["T"] == d}
                if not est:
                    cells.append("-      ")
                    continue
                err, _, n = summarize(est, ladder[d])
                cells.append(f"{err:.4f}{'*' if err > TOL else ' '}" + ("" if n == 17 else f"({n})"))
            hours = sum(r["cpu_s"] for r in sel if r["T"] == max(x["T"] for x in sel)) / 3600
            print(f"chi={chi:<10} {'  '.join(cells)}  {hours:.2f}")
        print("* exceeds tolerance")
