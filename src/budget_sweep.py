"""Extra sparse-Pauli-propagation budget tiers for the T_c(B,eps) resource
scaling curve: fills in budgets between and beyond the original coarse grid
([20_000, 100_000, 500_000] in sweep.py) so the frontier can be traced as a
function of B rather than evaluated at a single point.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
from pathlib import Path

from sweep import OBSERVABLE_QUBITS_PRIMARY, run_pauli_sweep, save_json

EXTRA_PP_BUDGETS = [5_000, 10_000, 50_000, 200_000, 1_000_000]

if __name__ == "__main__":
    t0 = time.time()
    results = run_pauli_sweep(OBSERVABLE_QUBITS_PRIMARY, budgets=EXTRA_PP_BUDGETS, max_workers=12)
    print(f"PP budget sweep: {len(results)} runs in {time.time()-t0:.1f}s", flush=True)
    save_json(results, f"pauli_prop_budgets_q{OBSERVABLE_QUBITS_PRIMARY}.json")
