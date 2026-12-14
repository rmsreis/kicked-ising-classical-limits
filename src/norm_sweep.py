"""
Rerun the sparse-Pauli caps to T = 10 (the deepest depth with an exact
reference), recording the retained operator norm alongside the expectation
value and the discarded coefficient mass.

The original sweeps did not store the norm. Expectation values and
dropped_mass reproduce the earlier files exactly; this adds norm_sq, the sum
of squared coefficients of the truncated operator (1 for the exact one).

Usage: python src/norm_sweep.py [--caps 2000,3000,...] [--workers 3] [--tmax 10]
Writes results/pauli_norm_T{tmax}_q62.json (resumable).
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from circuit import THETA_H_GRID  # noqa: E402
from pauli_prop import TruncationBudget, run_pauli_propagation  # noqa: E402
from topology import heavy_hex_edges  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
T_MAX = 10
QUBIT = 62
DEFAULT_CAPS = [2_000, 3_000, 5_000, 7_000, 10_000, 15_000, 20_000, 30_000, 50_000, 70_000,
                100_000, 150_000, 200_000, 350_000, 500_000, 1_000_000]


def job(theta_h: float, cap: int, t_max: int) -> dict:
    t0 = time.time()
    res = run_pauli_propagation(heavy_hex_edges(), theta_h, t_max, QUBIT,
                                TruncationBudget(max_terms=cap, coeff_threshold=1e-10))
    return {
        "theta_h": float(theta_h),
        "budget_terms": cap,
        "observable_qubit": QUBIT,
        "expval": res["expval"].tolist(),
        "n_terms": res["n_terms"].tolist(),
        "dropped_mass": res["dropped_mass"].tolist(),
        "norm_sq": res["norm_sq"].tolist(),
        "runtime_s": time.time() - t0,
    }


if __name__ == "__main__":
    args = sys.argv[1:]
    caps, workers = DEFAULT_CAPS, 3
    if "--caps" in args:
        caps = [int(float(c)) for c in args[args.index("--caps") + 1].split(",")]
    if "--workers" in args:
        workers = int(args[args.index("--workers") + 1])
    t_max = int(args[args.index("--tmax") + 1]) if "--tmax" in args else T_MAX
    OUT = RESULTS / f"pauli_norm_T{t_max}_q62.json"
    rows = json.loads(OUT.read_text()) if OUT.exists() else []
    done = {(round(r["theta_h"], 4), r["budget_terms"]) for r in rows}
    jobs = [(float(th), c) for c in caps for th in THETA_H_GRID if (round(float(th), 4), c) not in done]
    print(f"{len(jobs)} jobs, {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(job, th, c, t_max) for th, c in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            OUT.write_text(json.dumps(rows))
            print(f"cap={r['budget_terms']} theta={r['theta_h']:.4f} ({r['runtime_s']:.0f}s)", flush=True)
