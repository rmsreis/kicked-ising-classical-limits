"""Extended bond-dimension validation on BlueQubit's mps.gpu device.

The local chi=64/128/256 spot check at theta_h=pi/4 (Fig. 4 in the report)
was still visibly drifting at chi=256 -- this pushes the same
light-cone-restricted circuits (identical to what mps_sim.py runs locally,
for a clean comparison) to much higher bond dimension on GPU, to see
whether it actually converges or keeps drifting.

Requires BLUEQUBIT_API_TOKEN in the environment. Does not write the token
anywhere.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bluequbit

from mps_sim import restricted_circuit_and_obs
from topology import heavy_hex_edges

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

THETA_PI4 = 0.7853981633974483
POINTS = [(THETA_PI4, 6), (THETA_PI4, 8)]
BOND_DIMS = [256, 512, 1024]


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

    for theta_h, T in POINTS:
        qc, n, obs_local = restricted_circuit_and_obs(edges, 127, theta_h, T, 62)
        pstr = pauli_z_string(n, obs_local)
        print(f"theta={theta_h:.4f} T={T}: {n}-qubit light-cone-restricted circuit", flush=True)

        for chi in BOND_DIMS:
            t0 = time.time()
            job = client.run(
                qc,
                device="mps.gpu",
                pauli_sum=[(pstr, 1.0)],
                options={"mps_bond_dimension": chi},
                job_name=f"kicked_ising_pi4_T{T}_chi{chi}",
            )
            dt = time.time() - t0
            cost = float(getattr(job, "cost", 0.0) or 0.0)
            total_cost += cost
            ev = job.expectation_value
            print(
                f"  chi={chi:>5}: expval={ev} cost=${cost:.4f} "
                f"runtime={getattr(job, 'run_time_ms', None)}ms wall={dt:.1f}s "
                f"(running total: ${total_cost:.4f})",
                flush=True,
            )
            results.append(
                {
                    "theta_h": theta_h,
                    "T": T,
                    "chi": chi,
                    "n_qubits": n,
                    "expval": ev,
                    "cost": cost,
                    "run_time_ms": getattr(job, "run_time_ms", None),
                }
            )
            RESULTS_DIR.mkdir(exist_ok=True)
            with open(RESULTS_DIR / "bluequbit_extended.json", "w") as f:
                json.dump(results, f, indent=2)

    print(f"\nTotal cost: ${total_cost:.4f}", flush=True)
