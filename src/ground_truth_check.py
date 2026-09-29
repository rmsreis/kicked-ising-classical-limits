"""Independent ground-truth cross-check for the resource-scaling curve:
instead of comparing Pauli-propagation tiers only against each other (the
self-consistency approach used everywhere else in this project), this runs
a genuine higher-fidelity reference -- BlueQubit's mps.gpu at high bond
dimension chi=512 -- at the *specific* (theta, T) points that actually
determine the T_c=6 and T_c=8 crossings for the 30k-350k budget tiers (the
worst-case theta at each T for those tiers, from
analysis.worst_case_error_per_T's worst_theta_per_T output), rather than a
full grid. Checks whether the PP self-consistency error (PP tier vs. PP
best-available reference) actually tracks the error against this external,
independent reference.

Requires BLUEQUBIT_API_TOKEN in the environment. Does not write the token
anywhere.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bluequbit

from circuit import THETA_H_GRID
from mps_sim import restricted_circuit_and_obs
from topology import heavy_hex_edges

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
OUT_PATH = RESULTS_DIR / "ground_truth_chi512_q62.json"

CHI = 512
COST_CAP_USD = 20.0

# (theta_h grid index, T) pairs: the worst-case theta at each T in {5..9}
# across the 30k/50k/100k/150k/200k/350k PP budget tiers -- see analysis.py's
# worst_case_error_per_T(pp_table, chi_modest=1_000_000, chi_lower=B) for how
# these were identified. Indices into THETA_H_GRID (index*pi/32): 7->0.6872,
# 8->0.7854 (pi/4), 9->0.8836, 10->0.9817, 11->1.0799, 12->1.1781.
POINTS = [
    (8, 5),
    (11, 5),
    (10, 6),
    (11, 6),
    (12, 6),
    (9, 7),
    (8, 7),
    (9, 8),
    (7, 9),
]


def pauli_z_string(n: int, local_qubit: int) -> str:
    label = ["I"] * n
    label[local_qubit] = "Z"
    return "".join(reversed(label))


if __name__ == "__main__":
    # `--full-grid T` checks every interior angle at depth T (the Clifford
    # endpoints are exact) and writes to its own file, so the original
    # 9-point results are never overwritten. Reruns skip points already saved.
    if len(sys.argv) == 3 and sys.argv[1] == "--full-grid":
        grid_T = int(sys.argv[2])
        POINTS = [(i, grid_T) for i in range(1, len(THETA_H_GRID) - 1)]
        OUT_PATH = RESULTS_DIR / f"ground_truth_chi512_T{grid_T}_grid_q62.json"

    if "BLUEQUBIT_API_TOKEN" not in os.environ:
        sys.exit("Set BLUEQUBIT_API_TOKEN in the environment first.")

    client = bluequbit.init()
    edges = heavy_hex_edges()
    results = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else []
    done = {(round(r["theta_h"], 4), r["T"]) for r in results}
    POINTS = [(i, T) for i, T in POINTS if (round(float(THETA_H_GRID[i]), 4), T) not in done]
    total_cost = sum(r.get("cost", 0.0) for r in results)

    for theta_idx, T in POINTS:
        theta_h = float(THETA_H_GRID[theta_idx])
        qc, n, obs_local = restricted_circuit_and_obs(edges, 127, theta_h, T, 62)
        pstr = pauli_z_string(n, obs_local)
        t0 = time.time()
        job = client.run(
            qc,
            device="mps.gpu",
            pauli_sum=[(pstr, 1.0)],
            options={"mps_bond_dimension": CHI},
            job_name=f"ground_truth_T{T}_th{theta_h:.4f}_chi{CHI}",
        )
        dt = time.time() - t0
        cost = float(getattr(job, "cost", 0.0) or 0.0)
        total_cost += cost
        ev = job.expectation_value
        print(
            f"T={T} theta={theta_h:.4f} n={n:>3}: expval={ev} cost=${cost:.4f} "
            f"runtime={getattr(job, 'run_time_ms', None)}ms wall={dt:.1f}s "
            f"(running total: ${total_cost:.4f})",
            flush=True,
        )
        results.append(
            {"theta_h": theta_h, "T": T, "chi": CHI, "n_lightcone_qubits": n, "expval": ev, "cost": cost}
        )
        RESULTS_DIR.mkdir(exist_ok=True)
        with open(OUT_PATH, "w") as f:
            json.dump(results, f, indent=2)

        if total_cost > COST_CAP_USD:
            print(f"\nCOST CAP (${COST_CAP_USD:.2f}) exceeded -- stopping early.", flush=True)
            break

    print(f"\nTotal cost: ${total_cost:.4f}, {len(results)} points saved to {OUT_PATH}", flush=True)
