"""Second round of sparse-Pauli-propagation budget tiers: fills in the
well-behaved range (below the cost cliff discovered between 500,000 and
1,000,000 in budget_sweep.py -- per-point cost jumped from a ~B^1.12 trend
to an observed ~B^3.0 jump there) to strengthen the T_c(B) fit from 6 to 14
points. Deliberately stays under 500,000.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time

from sweep import OBSERVABLE_QUBITS_PRIMARY, run_pauli_sweep, save_json

EXTRA_PP_BUDGETS = [2_000, 3_000, 7_000, 15_000, 30_000, 70_000, 150_000, 350_000]

if __name__ == "__main__":
    t0 = time.time()
    results = run_pauli_sweep(OBSERVABLE_QUBITS_PRIMARY, budgets=EXTRA_PP_BUDGETS, max_workers=12)
    print(f"PP budget sweep 2: {len(results)} runs in {time.time()-t0:.1f}s", flush=True)
    save_json(results, f"pauli_prop_budgets2_q{OBSERVABLE_QUBITS_PRIMARY}.json")
