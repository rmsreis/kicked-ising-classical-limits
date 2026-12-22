"""Compare published and local values of <Z_62> at T = 20 without an exact interior grid.

Prints (1) the spread of the published methods on the k*pi/32 grid, (2) the
largest difference of each local run (Pauli caps, belief-propagation tensor
network at each chi) from each published curve, and (3) the interior angles
one by one. Published curves:
  results/external/begusic_gray_chan_2024_methods_T20_q62.csv
      from github.com/tbegusic/arxiv-2308.05077-data, column 5b (same grid)
  Z62TrotterSteps20BPTNS.npz
      from github.com/JoeyT1994/BP-TNS-Data (grid in steps of 0.05,
      interpolated here with a cubic spline, uncertainty below 0.001).
      That repository states no licence, so the file is not included here:
      download it into results/external/. Without it those columns are skipped.
A small difference here is agreement between approximations, not accuracy.

Usage: python src/twenty_steps.py
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

RESULTS = Path(__file__).resolve().parents[1] / "results"
EXT = RESULTS / "external"
TINDALL = EXT / "Z62TrotterSteps20BPTNS.npz"
T = 20
GRID = np.arange(17) * math.pi / 32


def published() -> dict[str, np.ndarray]:
    with open(EXT / "begusic_gray_chan_2024_methods_T20_q62.csv") as f:
        rows = list(csv.DictReader(x for x in f if not x.startswith('#')))
    out = {n.upper(): np.array([float(r[n]) for r in rows]) for n in ("mix", "pepo", "peps", "spd")}
    if not TINDALL.exists():
        print(f"{TINDALL.name} not found in {TINDALL.parent}; skipping the Tindall et al. columns (see the docstring)")
        return out
    with np.load(TINDALL) as d:
        x = np.concatenate([[0.0], d["thetahs"], [math.pi / 2]])
        for col, name in (("Z62Chi500", "BP500"), ("Z62ChiInf", "BPinf")):
            out[name] = CubicSpline(x, np.concatenate([[1.0], d[col], [0.0]]))(GRID)
    return out


def local() -> dict[str, np.ndarray]:
    """Local T = 20 runs; angles not yet run are NaN."""
    out: dict[str, np.ndarray] = {}

    def put(name, k, v):
        out.setdefault(name, np.full(17, np.nan))[k] = v

    for f in ("pauli_prop_q62.json", "pauli_prop_budgets2_q62.json", "pauli_prop_budgets_q62.json"):
        for r in json.loads((RESULTS / f).read_text()):
            if r["budget_terms"] in (100000, 500000, 1000000) and len(r["expval"]) > T:
                put(f"cap{r['budget_terms']:.0e}".replace("e+0", "e"), round(r["theta_h"] * 32 / math.pi), r["expval"][T])
    for r in json.loads((RESULTS / "bp_tn_q62.json").read_text()):
        if r["T"] == T:
            put(f"net{r['chi']}", r["k"], r["expval"])
    return out


if __name__ == "__main__":
    pub, loc = published(), local()
    every = np.array(list(pub.values()))
    spread = every.max(0) - every.min(0)
    print(f"published curves: largest spread {spread.max():.3f} at k={spread.argmax()}; above 0.02 at k={list(np.where(spread > 0.02)[0])}")
    print("\nlargest |difference| at T=20 (k)".ljust(18) + "".join(n.rjust(14) for n in pub))
    for name, v in {**pub, **loc}.items():
        n = int(np.isfinite(v).sum())
        cells = [np.abs(v - p) for p in pub.values()]
        print(f"{name:<12}n={n:<3}" + "".join(f"{np.nanmax(c):.4f} ({np.nanargmax(c)})".rjust(14) for c in cells))
    cols = {**pub, **loc}
    print("\n k " + "".join(n.rjust(9) for n in cols))
    for k in range(1, 16):
        print(f"{k:2d} " + "".join(f"{v[k]:9.4f}" for v in cols.values()))
