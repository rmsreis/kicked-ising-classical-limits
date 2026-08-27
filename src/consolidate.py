"""Merges every data source collected during the sweep (coarse MPS grid,
fine MPS grid, exact stabilizer simulation at the two Clifford theta_h
points, and Pauli propagation) into one clean table:
  table[theta_h][chi][T] -> expval
plus a parallel Pauli-propagation table:
  pp_table[theta_h][budget][T] -> expval

Two interior grid points (theta_h = 1.3744, 1.4726 at chi=64) and the exact
Clifford endpoint (theta_h = pi/2, all chi) could not be produced by Aer's
MPS backend -- it crashed on every attempt regardless of concurrency (see
fine_sweep_retry.py log). theta_h=pi/2 is filled with the exact stabilizer
result instead (better than any MPS run: it's exact, not just converged).
The two 1.37/1.47 gaps are left as genuine gaps in the chi=64 table --
Pauli propagation is reported separately for them since it's already
well-converged there (see report), but is a different method and isn't
substituted into the MPS table.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from circuit import THETA_H_GRID
from exact_sim import stabilizer_expectation_full_device
from topology import heavy_hex_edges

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
CLIFFORD_THETAS = {0.0, round(np.pi / 2, 10)}


def build_mps_table() -> dict:
    coarse = json.loads((RESULTS_DIR / "mps_q62.json").read_text())
    fine = json.loads((RESULTS_DIR / "mps_fine_q62.json").read_text())

    table: dict = {}
    for r in coarse + fine:  # fine entries added after coarse -> take precedence on overlap
        th = round(r["theta_h"], 4)
        chi = r["chi"]
        table.setdefault(th, {}).setdefault(chi, {})
        for T, v in zip(r["t_values"], r["expval"]):
            table[th][chi][T] = v

    # chi=128 tier run on BlueQubit's mps.gpu backend instead of local Aer
    # (see chi128_bluequbit_sweep.py) -- flat list of {theta_h, T, chi,
    # expval} rows, one job per point, rather than the coarse/fine format's
    # one-row-per-theta-with-a-T-list (local Aer sweeps batch several T
    # values from one circuit build; each BlueQubit job is a single
    # standalone submission, so there's no list to unpack here).
    bq_path = RESULTS_DIR / "mps_chi128_bluequbit_q62.json"
    if bq_path.exists():
        for r in json.loads(bq_path.read_text()):
            th = round(r["theta_h"], 4)
            table.setdefault(th, {}).setdefault(r["chi"], {})
            table[th][r["chi"]][r["T"]] = r["expval"]

    edges = heavy_hex_edges()
    all_T = sorted({T for th_d in table.values() for chi_d in th_d.values() for T in chi_d})
    for th in THETA_H_GRID:
        th_r = round(th, 4)
        if abs(th) < 1e-9 or abs(th - np.pi / 2) < 1e-9:
            table.setdefault(th_r, {})
            for chi in [16, 32, 64]:
                table[th_r].setdefault(chi, {})
                for T in all_T:
                    if T not in table[th_r][chi]:
                        table[th_r][chi][T] = stabilizer_expectation_full_device(edges, th, T, 62)
    return table


def build_pp_table() -> dict:
    pp = json.loads((RESULTS_DIR / "pauli_prop_q62.json").read_text())
    for extra_name in ("pauli_prop_budgets_q62.json", "pauli_prop_budgets2_q62.json"):
        extra_path = RESULTS_DIR / extra_name
        if extra_path.exists():
            pp = pp + json.loads(extra_path.read_text())
    table: dict = {}
    for r in pp:
        th = round(r["theta_h"], 4)
        budget = r["budget_terms"]
        table.setdefault(th, {}).setdefault(budget, {})
        for T, v in enumerate(r["expval"]):
            table[th][budget][T] = v
    return table


if __name__ == "__main__":
    mps = build_mps_table()
    pp = build_pp_table()
    print(f"MPS table: {len(mps)} theta values")
    for th in sorted(mps):
        chis = sorted(mps[th])
        print(f"  theta={th}: chi={chis}, T range per chi={[len(mps[th][c]) for c in chis]}")
    print(f"PP table: {len(pp)} theta values")
