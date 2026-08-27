"""chi=128 MPS tier for the T_c(B,eps) resource scaling curve, run on
BlueQubit's mps.gpu backend rather than local Aer (see chi128_sweep.py for
the local-Aer version) -- local Aer proved much slower than expected for
this project's other sweeps, so this pushes the same light-cone-restricted
circuits (identical construction to mps_sim.py, for a clean comparison,
same pattern as bluequbit_extended.py) to BlueQubit's GPU MPS simulator.

T-ordered (cheapest/smallest lightcone first) with theta_h as the inner
loop, not the reverse: if the cost cap below is hit partway through, we end
up with full 17-theta coverage at every T we completed rather than partial
theta coverage across all T -- worst_case_error_per_T needs full angle
coverage at a given T to be meaningful, so this ordering degrades
gracefully.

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
OUT_PATH = RESULTS_DIR / "mps_chi128_bluequbit_q62.json"

T_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]
CHI = 128
COST_CAP_USD = 75.0


def pauli_z_string(n: int, local_qubit: int) -> str:
    label = ["I"] * n
    label[local_qubit] = "Z"
    return "".join(reversed(label))


if __name__ == "__main__":
    if "BLUEQUBIT_API_TOKEN" not in os.environ:
        sys.exit("Set BLUEQUBIT_API_TOKEN in the environment first.")

    client = bluequbit.init()
    edges = heavy_hex_edges()
    results = []
    total_cost = 0.0
    stopped_early = False

    for T in T_VALUES:
        for theta_h in THETA_H_GRID:
            qc, n, obs_local = restricted_circuit_and_obs(edges, 127, theta_h, T, 62)
            pstr = pauli_z_string(n, obs_local)
            t0 = time.time()
            job = client.run(
                qc,
                device="mps.gpu",
                pauli_sum=[(pstr, 1.0)],
                options={"mps_bond_dimension": CHI},
                job_name=f"kicked_ising_chi128_T{T}_th{theta_h:.4f}",
            )
            dt = time.time() - t0
            cost = float(getattr(job, "cost", 0.0) or 0.0)
            total_cost += cost
            ev = job.expectation_value
            print(
                f"T={T:>2} theta={theta_h:.4f} n={n:>3}: expval={ev} cost=${cost:.4f} "
                f"runtime={getattr(job, 'run_time_ms', None)}ms wall={dt:.1f}s "
                f"(running total: ${total_cost:.4f})",
                flush=True,
            )
            results.append(
                {
                    "theta_h": theta_h,
                    "T": T,
                    "chi": CHI,
                    "n_lightcone_qubits": n,
                    "expval": ev,
                    "cost": cost,
                    "run_time_ms": getattr(job, "run_time_ms", None),
                }
            )
            RESULTS_DIR.mkdir(exist_ok=True)
            with open(OUT_PATH, "w") as f:
                json.dump(results, f, indent=2)

            if total_cost > COST_CAP_USD:
                print(f"\nCOST CAP (${COST_CAP_USD:.2f}) exceeded at ${total_cost:.4f} -- stopping early.", flush=True)
                stopped_early = True
                break
        if stopped_early:
            break

    print(f"\n{'STOPPED EARLY, ' if stopped_early else ''}Total cost: ${total_cost:.4f}, {len(results)} points saved to {OUT_PATH}", flush=True)
