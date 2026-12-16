"""Repeat the exact-referenced test on single-site observables other than Z_62.

For a qubit q this script
  run:   runs capped sparse Pauli propagation of Z_q at the 17 angles,
  score: compares it, the belief-propagation tensor network (bp_tn.py
         --lightcone --qubit q) and, if present, the threshold-based SPD
         code (spd_external.py --qubit q) with exact values from tn_exact.py
         (--qubit q, split h = 3).

The exact values at the interior angles come from tn_exact.py alone. They
are checked here against the untruncated tensor network of bp_tn.py, which
is an independent calculation and exact to 1e-10 through T = 6 on qubit 62.
At the two Clifford endpoints every method is exact and the capped Pauli
value is used.

Usage: python qubit_study.py run --qubit 53 [--caps 100000,1000000] [--tmax 9] [--workers 8]
       python qubit_study.py score --qubit 53
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

RESULTS = Path(__file__).resolve().parents[1] / "results"
TOL = 0.02


def pauli_job(args):
    from pauli_prop import TruncationBudget, run_pauli_propagation
    from topology import heavy_hex_edges

    k, cap, t_max, qubit = args
    t0 = time.time()
    res = run_pauli_propagation(heavy_hex_edges(), k * math.pi / 32, t_max, qubit,
                                TruncationBudget(max_terms=cap, coeff_threshold=1e-10))
    return {"qubit": qubit, "k": k, "theta_h": k * math.pi / 32, "budget_terms": cap,
            "expval": [float(x) for x in res["expval"]],
            "norm_sq": [float(x) for x in res["norm_sq"]], "runtime_s": time.time() - t0}


def load_exact(qubit: int, pauli: dict) -> dict:
    """{T: {k: value}} from tn_exact files, Clifford endpoints from the Pauli runs."""
    out = {}
    for path in sorted(RESULTS.glob(f"tn_exact_T*_q{qubit}.json")):
        T = int(path.name.split("_T")[1].split("_")[0])
        vals = {r["k"]: r["expval"] for r in json.loads(path.read_text()) if r["h"] == 3}
        if len(vals) == 15:
            for k in (0, 16):
                vals[k] = next(v for (kk, _, TT), v in pauli.items() if kk == k and TT == T)
            out[T] = vals
    return out


def max_err(est: dict, exact: dict):
    errs = {k: abs(v - exact[k]) for k, v in est.items() if k in exact}
    if not errs:
        return None
    worst = max(errs, key=errs.get)
    return errs[worst], worst, len(errs)


def cell(res) -> str:
    if res is None:
        return "-".ljust(13)
    e, k, n = res
    return f"{e:.4f}{'*' if e > TOL else ' '}(k={k}{'' if n == 17 else f',n={n}'})".ljust(13)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "score"])
    ap.add_argument("--qubit", type=int, required=True)
    ap.add_argument("--caps", default="100000,1000000")
    ap.add_argument("--tmax", type=int, default=9)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    pp_path = RESULTS / f"pauli_prop_caps_q{a.qubit}.json"

    if a.mode == "run":
        rows = json.loads(pp_path.read_text()) if pp_path.exists() else []
        done = {(r["k"], r["budget_terms"]) for r in rows if len(r["expval"]) > a.tmax and "norm_sq" in r}
        jobs = [(k, int(c), a.tmax, a.qubit) for c in a.caps.split(",") for k in range(17) if (k, int(c)) not in done]
        with ProcessPoolExecutor(a.workers) as ex:
            for f in as_completed([ex.submit(pauli_job, j) for j in jobs]):
                r = f.result()
                rows = [x for x in rows if (x["k"], x["budget_terms"]) != (r["k"], r["budget_terms"])] + [r]
                pp_path.write_text(json.dumps(sorted(rows, key=lambda x: (x["budget_terms"], x["k"])), indent=1))
                print(f"cap={r['budget_terms']} k={r['k']} {r['runtime_s']:.0f}s", flush=True)
        sys.exit()

    pauli = {(r["k"], r["budget_terms"], T): v for r in json.loads(pp_path.read_text()) for T, v in enumerate(r["expval"])}
    exact = load_exact(a.qubit, pauli)
    depths = sorted(exact)
    print(f"Z_{a.qubit}: exact values at T = {depths}; maximum error over the grid (angle index), * exceeds {TOL}")
    print("method".ljust(24) + "".join(f"T={T}".ljust(13) for T in depths))
    for cap in sorted({b for (_, b, _) in pauli}):
        print(f"Pauli top-B {cap:<12}" + "".join(
            cell(max_err({k: v for (k, b, TT), v in pauli.items() if b == cap and TT == T}, exact[T])) for T in depths))
    spd_path = RESULTS / f"spd_external_q{a.qubit}.json"
    if spd_path.exists():
        runs = json.loads(spd_path.read_text())
        for thr in sorted({r["threshold"] for r in runs}, reverse=True):
            print(f"SPD delta={thr:<13g}" + "".join(
                cell(max_err({r["k"]: r["expval"] for r in runs if r["threshold"] == thr and r["T"] == T}, exact[T])) for T in depths))
    runs = [r for f in sorted(RESULTS.glob(f"bp_tn_cone_q{a.qubit}*.json")) for r in json.loads(f.read_text())]
    if runs:
        for chi in sorted({r["chi"] for r in runs}, key=lambda c: (c == 0, c)):
            name = "BP TN untruncated" if chi == 0 else f"BP TN chi={chi}"
            print(name.ljust(24) + "".join(
                cell(max_err({r["k"]: r["expval"] for r in runs if r["chi"] == chi and r["T"] == T}, exact[T])) for T in depths))
