"""
Test truncation diagnostics of sparse Pauli propagation against the exact
reference ladder (results/exact_reference_q62.csv).

1. Discarded coefficient mass as a rigorous bound.
   Each truncation removes an operator delta_k whose operator norm is at
   most the sum of the absolute values of its coefficients. The remaining
   layers are unitary conjugations, which preserve operator norm, and the
   total error operator is the sum of the evolved delta_k. Hence

       |<Z>_truncated - <Z>_exact|  <=  sum_k l1(delta_k)  =  dropped_mass.

   This script checks the inequality on every (cap, angle, depth) with an
   exact value and reports how loose it is.

2. Retained operator norm (needs results/pauli_norm_T{T}_q62.json from
   norm_sweep.py). The exact operator has sum of squared coefficients 1;
   lost = 1 - norm_sq is the Hilbert-Schmidt weight removed. It is not a
   bound on the error in the state |0...0>, but it is cheap, and we report
   how well it ranks and predicts the true error.

Usage: python src/error_bound.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exact_dataset  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
PP_FILES = ["pauli_prop_q62.json", "pauli_prop_budgets_q62.json", "pauli_prop_budgets2_q62.json"]
# Deepest norm sweep available (norm_sweep.py writes one file per maximum depth).
NORM_FILE = max(RESULTS.glob("pauli_norm_T*_q62.json"),
                key=lambda f: int(f.name.split("_T")[1].split("_")[0]),
                default=RESULTS / "pauli_norm_T10_q62.json")
TOL = 0.02
ACTIVE = 1e-9  # truncation counts as active when the lost norm exceeds this


def load_runs(files) -> dict:
    """{(cap, k): row} with per-depth lists."""
    out = {}
    for f in files:
        path = RESULTS / f if not isinstance(f, Path) else f
        for r in json.loads(path.read_text()):
            out[(r["budget_terms"], int(round(r["theta_h"] / (np.pi / 32))))] = r
    return out


def spearman(x, y) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


if __name__ == "__main__":
    exact = exact_dataset.load()
    runs = load_runs(PP_FILES)
    caps = sorted({c for c, _ in runs})
    depths = [T for T in sorted(exact) if T >= 5]

    print("1. dropped_mass as a bound on the true error")
    mass = np.array([[runs[b, k]["dropped_mass"][5] for k in range(1, 16)] for b in caps])
    print(f"T=5 mass > 2 at {int((mass > 2).sum())}/{mass.size} interior points, "
          f"on {int((mass.max(axis=1) > 2).sum())}/{len(caps)} caps")
    print("T   points  violations  truncated  bound<tol  err>tol  median bound/err  min bound/err")
    for T in depths:
        n = viol = trunc = cert = bad = 0
        ratios = []
        for (cap, k), r in runs.items():
            err, dm = abs(r["expval"][T] - exact[T][k]), r["dropped_mass"][T]
            n += 1
            viol += err > dm + 1e-6  # 1e-6: allowance for float sums
            trunc += dm > 1e-6
            cert += dm <= TOL
            bad += err > TOL
            if err > 1e-6 and dm > 1e-6:
                ratios.append(dm / err)
        print(f"{T:<3} {n:<7} {viol:<11} {trunc:<10} {cert:<10} {bad:<8} "
              f"{np.median(ratios):<17.3g} {min(ratios):.3g}")
    print()
    print("Depth certified by the bound (largest t with dropped_mass <= tol at all angles and depths <= t)")
    print("versus the exact validated depth")
    for cap in caps:
        cert = 0
        for T in range(1, 21):
            if max(runs[(cap, k)]["dropped_mass"][T] for k in range(17)) > TOL:
                break
            cert = T
        est = {(T, k): runs[(cap, k)]["expval"][T] for T in exact for k in range(17)}
        val = exact_dataset.score(est, TOL)["T_val"]
        print(f"B={cap:<9} certified {cert}   validated {val}")

    if not NORM_FILE.exists():
        sys.exit("\n(no norm file; run src/norm_sweep.py for part 2)")
    nruns = load_runs([NORM_FILE])
    depths = [T for T in depths if all(len(r["norm_sq"]) > T for r in nruns.values())]
    print()
    print("2. retained-norm diagnostic, lost = 1 - norm_sq")
    print("T   points  Spearman(err, lost)  Spearman(err, dropped_mass)  max err where lost<1e-3  min lost where err>tol")
    for T in depths:
        err, lost, dm = [], [], []
        for (cap, k), r in nruns.items():
            e = abs(r["expval"][T] - exact[T][k])
            lo = 1.0 - r["norm_sq"][T]
            if lo > ACTIVE:
                err.append(e), lost.append(lo), dm.append(r["dropped_mass"][T])
        err, lost, dm = map(np.array, (err, lost, dm))
        safe = err[lost < 1e-3].max() if (lost < 1e-3).any() else float("nan")
        alarm = lost[err > TOL].min() if (err > TOL).any() else float("nan")
        print(f"{T:<3} {len(err):<7} {spearman(err, lost):<20.2f} {spearman(err, dm):<28.2f} {safe:<24.3g} {alarm:.3g}")
    print()
    print("Threshold rule 'accept if lost <= x' over all truncated points with T in", depths)
    allp = [(abs(r["expval"][T] - exact[T][k]), 1.0 - r["norm_sq"][T])
            for (cap, k), r in nruns.items() for T in depths if 1.0 - r["norm_sq"][T] > ACTIVE]
    e, lo = map(np.array, zip(*allp))
    for x in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1):
        acc = lo <= x
        print(f"x={x:<7g} accepted {acc.sum():>4}/{len(e)}  of which wrong (err>tol) {int((e[acc] > TOL).sum()):>3}  "
              f"rejected but fine {int((e[~acc] <= TOL).sum()):>4}  max err accepted {e[acc].max() if acc.any() else 0:.4f}")
