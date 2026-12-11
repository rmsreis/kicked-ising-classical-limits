"""Orchestrates the theta_h x T x resource-budget sweep for both methods and
saves raw results to results/. Parallelized across theta_h with
multiprocessing (each theta's sweep is independent, and this machine has 32
cores) since a single process running the whole 17-point grid sequentially
would be far slower than necessary.
"""
from __future__ import annotations

import os

# Must be set before numpy/qiskit-aer are imported anywhere in the process
# tree: each worker below is a separate OS process running one (theta,
# budget) point, and true process-level parallelism across the 32 cores
# requires each worker to stick to a single thread internally -- otherwise
# every worker's BLAS/OpenMP calls oversubscribe the machine and everything
# gets slower, not faster.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from circuit import THETA_H_GRID
from mps_sim import run_mps_sweep_T
from pauli_prop import TruncationBudget, run_pauli_propagation
from topology import heavy_hex_edges

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

OBSERVABLE_QUBITS_PRIMARY = 62  # paper's headline observable
OBSERVABLE_QUBITS_SECONDARY = [0, 26, 55, 90, 118]  # spread across the device, varying distance from 62

PP_BUDGETS = [20_000, 100_000, 500_000]
PP_T_MAX = 20

# chi=128 is kept out of the full grid deliberately: a single (theta, T=20)
# point measured at ~14 minutes, and even 64->128 wasn't clearly converged
# (~0.02 gap) -- see report. It's used only for targeted spot-checks, not
# swept over all 17 theta values.
MPS_CHIS = [16, 32, 64]
MPS_T_VALUES = [1, 2, 3, 4, 6, 8, 10, 12, 14, 17, 20, 24]


def _pp_job(theta_h: float, budget_terms: int, observable_qubit: int) -> dict:
    edges = heavy_hex_edges()
    budget = TruncationBudget(max_terms=budget_terms, coeff_threshold=1e-10)
    t0 = time.time()
    res = run_pauli_propagation(edges, theta_h, PP_T_MAX, observable_qubit, budget)
    res["runtime_s"] = time.time() - t0
    res["budget_terms"] = budget_terms
    res["observable_qubit"] = observable_qubit
    res["expval"] = res["expval"].tolist()
    res["n_terms"] = res["n_terms"].tolist()
    res["dropped_mass"] = res["dropped_mass"].tolist()
    res["norm_sq"] = res["norm_sq"].tolist()
    return res


def _mps_job(theta_h: float, chi: int, observable_qubit: int) -> dict:
    edges = heavy_hex_edges()
    res = run_mps_sweep_T(edges, 127, theta_h, MPS_T_VALUES, observable_qubit, chi=chi)
    res["t_values"] = res["t_values"].tolist()
    res["expval"] = res["expval"].tolist()
    res["runtime_s"] = res["runtime_s"].tolist()
    res["n_lightcone_qubits"] = res["n_lightcone_qubits"].tolist()
    res["observable_qubit"] = observable_qubit
    return res


def run_pauli_sweep(observable_qubit: int, thetas=None, budgets=None, max_workers: int = 16) -> list[dict]:
    thetas = THETA_H_GRID if thetas is None else thetas
    budgets = PP_BUDGETS if budgets is None else budgets
    jobs = [(th, b) for th in thetas for b in budgets]
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_pp_job, th, b, observable_qubit): (th, b) for th, b in jobs}
        for fut in as_completed(futs):
            th, b = futs[fut]
            try:
                results.append(fut.result())
            except Exception as e:  # noqa: BLE001
                print(f"PP FAILED theta={th} budget={b}: {e}")
    return results


def run_mps_sweep(observable_qubit: int, thetas=None, chis=None, max_workers: int = 16) -> list[dict]:
    thetas = THETA_H_GRID if thetas is None else thetas
    chis = MPS_CHIS if chis is None else chis
    jobs = [(th, c) for th in thetas for c in chis]
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_mps_job, th, c, observable_qubit): (th, c) for th, c in jobs}
        for fut in as_completed(futs):
            th, c = futs[fut]
            try:
                results.append(fut.result())
            except Exception as e:  # noqa: BLE001
                print(f"MPS FAILED theta={th} chi={c}: {e}")
    return results


def save_json(obj, name: str):
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / name, "w") as f:
        json.dump(obj, f)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["pp", "mps", "both"], default="both")
    parser.add_argument("--qubit", type=int, default=OBSERVABLE_QUBITS_PRIMARY)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    if args.method in ("pp", "both"):
        t0 = time.time()
        pp_results = run_pauli_sweep(args.qubit, max_workers=args.workers)
        print(f"Pauli propagation sweep: {len(pp_results)} runs in {time.time()-t0:.1f}s")
        save_json(pp_results, f"pauli_prop_q{args.qubit}.json")

    if args.method in ("mps", "both"):
        t0 = time.time()
        mps_results = run_mps_sweep(args.qubit, max_workers=args.workers)
        print(f"MPS sweep: {len(mps_results)} runs in {time.time()-t0:.1f}s")
        save_json(mps_results, f"mps_q{args.qubit}.json")
