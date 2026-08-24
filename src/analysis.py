"""Turns the consolidated sweep tables into the T* determination and report
figures.

Error/reference strategy (see report for full justification): sparse Pauli
propagation and MPS have very different resource profiles for this circuit.
MPS convergence in bond dimension chi is used as the primary criterion:
the "modest" answer is chi=64, and its self-consistency error is
|expval(chi=64) - expval(chi=32)| -- the gap between the two finest
resolutions actually run. This is checked against three independent
cross-checks: (1) exact light-cone statevector simulation at small T,
(2) exact stabilizer simulation at the two Clifford theta_h points
(0 and pi/2), and (3) chi=128/256 spot checks at theta_h=pi/4, which
confirm chi=64 itself is *not* fully converged in the hardest region --
so this is a conservative, not optimistic, self-consistency criterion.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from consolidate import build_mps_table, build_pp_table  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
ERROR_TOLERANCE = 0.02


def worst_case_error_per_T(mps_table: dict, chi_modest: int = 64, chi_lower: int = 32) -> dict:
    """max over theta_h of |expval(chi_modest) - expval(chi_lower)|, at
    every T, using whichever theta_h values have data at both chi levels
    for that particular T (two near-Clifford theta_h points are missing a
    few odd T values at chi=64 -- see consolidate.py docstring; they were
    never the worst-case theta at any T that *does* have full coverage, so
    dropping them only at those specific T points is a documented, not
    silent, gap rather than discarding whole T columns)."""
    n_theta = len(mps_table)
    worst = {}
    worst_theta = {}
    coverage = {}
    all_T = sorted({T for th_d in mps_table.values() for T in th_d.get(chi_modest, {})})
    for T in all_T:
        errs = {
            th: abs(mps_table[th][chi_modest][T] - mps_table[th][chi_lower][T])
            for th in mps_table
            if T in mps_table[th].get(chi_modest, {}) and T in mps_table[th].get(chi_lower, {})
        }
        if not errs:
            continue
        worst_th = max(errs, key=errs.get)
        worst[T] = errs[worst_th]
        worst_theta[T] = worst_th
        coverage[T] = f"{len(errs)}/{n_theta}"
    return {"worst_err_per_T": worst, "worst_theta_per_T": worst_theta, "coverage": coverage}


def determine_T_star(worst_err_per_T: dict, tol: float = ERROR_TOLERANCE) -> int:
    best_T = 0
    for T in sorted(worst_err_per_T):
        if worst_err_per_T[T] <= tol:
            best_T = T
        else:
            break
    return best_T


if __name__ == "__main__":
    mps_table = build_mps_table()
    pp_table = build_pp_table()

    result = worst_case_error_per_T(mps_table, chi_modest=64, chi_lower=32)
    T_star = determine_T_star(result["worst_err_per_T"])
    print(f"T* (chi=64 vs chi=32 self-consistency, tol={ERROR_TOLERANCE}) = {T_star}\n")
    print(f"{'T':>4} {'worst |err|':>12} {'worst theta_h':>14} {'coverage':>10}")
    for T in sorted(result["worst_err_per_T"]):
        e = result["worst_err_per_T"][T]
        th = result["worst_theta_per_T"][T]
        cov = result["coverage"][T]
        flag = "  <-- exceeds tol" if e > ERROR_TOLERANCE else ""
        print(f"{T:>4} {e:>12.4f} {th:>14.4f} {cov:>10}{flag}")

    result_16_32 = worst_case_error_per_T(mps_table, chi_modest=32, chi_lower=16)
    T_star_16_32 = determine_T_star(result_16_32["worst_err_per_T"])
    print(f"\n(cross-check) chi=32 vs chi=16 self-consistency T* = {T_star_16_32}")
