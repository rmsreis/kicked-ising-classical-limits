"""Run one <Z_62> point on a BlueQubit MPS backend and save it to its own file
(results/bq/<device>_T<T>_th<idx>_chi<chi>.json), so jobs can run in parallel.

Usage: BLUEQUBIT_API_TOKEN=... python bq_point.py DEVICE T THETA_INDEX CHI"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bluequbit

from circuit import THETA_H_GRID
from ground_truth_check import pauli_z_string
from mps_sim import restricted_circuit_and_obs
from topology import heavy_hex_edges

if __name__ == "__main__":
    device, T, idx, chi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    out = Path(__file__).resolve().parents[1] / "results" / "bq" / f"{device}_T{T}_th{idx}_chi{chi}.json"
    if out.exists():
        sys.exit(f"already done: {out.name}")
    theta_h = float(THETA_H_GRID[idx])
    qc, n, loc = restricted_circuit_and_obs(heavy_hex_edges(), 127, theta_h, T, 62)
    t0 = time.time()
    job = bluequbit.init().run(
        qc,
        device=device,
        pauli_sum=[(pauli_z_string(n, loc), 1.0)],
        options={"mps_bond_dimension": chi},
        job_name=f"{device}_T{T}_th{theta_h:.4f}_chi{chi}",
    )
    row = {"device": device, "theta_h": theta_h, "T": T, "chi": chi, "n_lightcone_qubits": n,
           "expval": job.expectation_value, "cost": float(getattr(job, "cost", 0.0) or 0.0),
           "wall_s": time.time() - t0}
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(row, indent=1))
    print(json.dumps(row), flush=True)
