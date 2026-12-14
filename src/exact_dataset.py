"""
Exact reference ladder for <Z_62> on the 127-qubit kicked-Ising circuit,
and a scorer for any approximate method.

Build:   python src/exact_dataset.py build
         writes results/exact_reference_q62.csv with one row per
         (T, theta_h) for every depth that has a complete 17-angle grid.
Score:   python src/exact_dataset.py score my_results.csv [--tol 0.02]
         my_results.csv needs the columns T, theta_h, expval. Prints the
         maximum error per depth and the validated depth (the largest t such
         that every depth 1..t is within the tolerance at every angle).

Sources of the reference values
  T = 1-4  untruncated Heisenberg-picture Pauli expansion (at most 2774 strings)
  T = 5-8  split-picture calculation of hybrid_exact.py (no truncation;
           different splits agree to about 1e-10)
  T = 9-10 split picture with each term contracted exactly as a tensor
           network (tn_exact.py, h = 3); at T = 7 and T = 9 this agrees with
           hybrid_exact.py to about 1e-10. The two Clifford end points of
           the grid (theta_h = 0 and pi/2) are exactly 1 and 0.
  The T = 9 values published by Begusic, Gray and Chan, Sci. Adv. 10,
  eadk4321 (2024), are kept in results/external/ as an independent check
  (maximum difference 1.8e-5, the precision of the published numbers); they
  are used for T = 9 only if results/tn_exact_T9_q62.json is missing.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

RESULTS = Path(__file__).resolve().parents[1] / "results"
DATASET = RESULTS / "exact_reference_q62.csv"
EXTERNAL_T9 = RESULTS / "external" / "begusic_gray_chan_2024_exact_T9_q62.csv"
N_ANGLES = 17
QUBIT = 62


def _grid() -> list[float]:
    return [float(t) for t in np.linspace(0, np.pi / 2, N_ANGLES)]


def _angle_index(theta_h: float) -> int:
    k = int(round(theta_h / (np.pi / 32)))
    if not 0 <= k < N_ANGLES or abs(theta_h - k * np.pi / 32) > 1e-3:
        raise ValueError(f"theta_h={theta_h} is not on the pi/32 grid")
    return k


def build() -> list[dict]:
    from hybrid_exact import heisenberg_operator
    from pauli_prop import expectation_on_zero_state
    from topology import heavy_hex_edges

    rows = []
    edges = heavy_hex_edges()
    for T in range(1, 5):
        for k, th in enumerate(_grid()):
            value = expectation_on_zero_state(heisenberg_operator(edges, th, T, QUBIT))
            rows.append({"T": T, "k": k, "theta_h": th, "expval": value,
                         "source": "untruncated Pauli expansion", "precision": 1e-12})
    for path in sorted(RESULTS.glob("hybrid_exact_T*_q62.json")):
        T = int(path.name.split("_T")[1].split("_")[0])
        by_k: dict = {}
        for r in json.loads(path.read_text()):
            by_k.setdefault(_angle_index(r["theta_h"]), {})[r["h"]] = r
        if len(by_k) < N_ANGLES:
            continue  # incomplete grid
        for k in sorted(by_k):
            r = by_k[k][max(by_k[k])]
            rows.append({"T": T, "k": k, "theta_h": _grid()[k], "expval": r["expval"],
                         "source": f"split picture h={r['h']} s={r['s']}", "precision": 1e-9})
    for path in sorted(RESULTS.glob("tn_exact_T*_q62.json")):
        T = int(path.name.split("_T")[1].split("_")[0])
        by_k = {r["k"]: r for r in json.loads(path.read_text())}
        if any(r["T"] == T for r in rows) or set(by_k) != set(range(1, N_ANGLES - 1)):
            continue  # already covered, or interior grid incomplete
        for k, value in ((0, 1.0), (N_ANGLES - 1, 0.0)):
            rows.append({"T": T, "k": k, "theta_h": _grid()[k], "expval": value,
                         "source": "Clifford point", "precision": 0.0})
        for k, r in by_k.items():
            rows.append({"T": T, "k": k, "theta_h": _grid()[k], "expval": r["expval"],
                         "source": f"split picture h={r['h']} s={r['s']}, tensor-network contraction",
                         "precision": 1e-9})
    if EXTERNAL_T9.exists() and not any(r["T"] == 9 for r in rows):
        lines = [ln for ln in EXTERNAL_T9.read_text().splitlines() if not ln.startswith("#")]
        for rec in csv.DictReader(lines):
            k = _angle_index(float(rec["theta_h"]))
            rows.append({"T": 9, "k": k, "theta_h": _grid()[k], "expval": float(rec["expval"]),
                         "source": "Begusic-Gray-Chan 2024 exact contraction", "precision": 1e-4})
    rows.sort(key=lambda r: (r["T"], r["k"]))
    with open(DATASET, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["T", "k", "theta_h", "expval", "source", "precision"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "theta_h": repr(r["theta_h"]), "expval": repr(float(r["expval"]))})
    return rows


def published_T9() -> list:
    """The 17 exact T = 9 values published by Begusic, Gray and Chan."""
    lines = [ln for ln in EXTERNAL_T9.read_text().splitlines() if not ln.startswith("#")]
    out = [None] * N_ANGLES
    for rec in csv.DictReader(lines):
        out[_angle_index(float(rec["theta_h"]))] = float(rec["expval"])
    return out


def load() -> dict:
    """Return {T: [17 exact values ordered by angle index]}."""
    out: dict = {}
    with open(DATASET) as f:
        for r in csv.DictReader(f):
            out.setdefault(int(r["T"]), [None] * N_ANGLES)[int(r["k"])] = float(r["expval"])
    return out


def score(estimates: dict, tol: float = 0.02) -> dict:
    """estimates: {(T, k): value}. Returns per-depth maximum error, the angle
    index where it occurs, coverage, and the validated depth."""
    exact = load()
    per_T = {}
    for T in sorted(exact):
        errs = {k: abs(estimates[(T, k)] - exact[T][k]) for k in range(N_ANGLES) if (T, k) in estimates}
        if errs:
            worst = max(errs, key=errs.get)
            per_T[T] = {"max_error": errs[worst], "k": worst, "n_angles": len(errs)}
    t_val = 0
    for T in sorted(exact):
        if T != t_val + 1 or T not in per_T or per_T[T]["n_angles"] < N_ANGLES or per_T[T]["max_error"] > tol:
            break
        t_val = T
    return {"per_T": per_T, "T_val": t_val, "deepest_exact": max(exact), "tol": tol}


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        rows = build()
        depths = sorted({r["T"] for r in rows})
        print(f"wrote {DATASET} ({len(rows)} rows, depths {depths})")
    elif len(sys.argv) >= 3 and sys.argv[1] == "score":
        tol = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 0.02
        est = {}
        with open(sys.argv[2]) as f:
            for r in csv.DictReader(f):
                est[(int(r["T"]), _angle_index(float(r["theta_h"])))] = float(r["expval"])
        res = score(est, tol)
        for T, v in res["per_T"].items():
            flag = "" if v["max_error"] <= tol else "  exceeds tolerance"
            print(f"T={T}: max error {v['max_error']:.2e} at theta_h = {v['k']}*pi/32 ({v['n_angles']} angles){flag}")
        bound = ">=" if res["T_val"] == res["deepest_exact"] else ""
        print(f"validated depth at tolerance {tol}: {bound}{res['T_val']} (exact reference available through T={res['deepest_exact']})")
    else:
        print(__doc__)
