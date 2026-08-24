"""Robustness check: does T*=4 (chi=64 vs chi=32 agreement within 2%) hold
for other qubits too, not just the paper's qubit 62? Checks T=4,5,6 at the
theta_h values that were worst-case for qubit 62, for a few qubits spread
across the device."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mps_sim import run_mps_point
from topology import heavy_hex_edges

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
QUBITS = [0, 26, 55, 90, 118]
THETAS = [0.6872, 0.7854, 0.8836, 0.9817, 1.0799, 1.1781]
T_VALUES = [4, 5, 6]
CHIS = [32, 64]


def _job(qubit, theta_h, T, chi):
    edges = heavy_hex_edges()
    r = run_mps_point(edges, 127, theta_h, T, qubit, chi=chi)
    return {"qubit": qubit, "theta_h": theta_h, "T": T, "chi": chi, "expval": r["expval"]}


if __name__ == "__main__":
    jobs = [(q, th, T, c) for q in QUBITS for th in THETAS for T in T_VALUES for c in CHIS]
    print(f"{len(jobs)} jobs", flush=True)
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_job, *j): j for j in jobs}
        for fut in as_completed(futs):
            j = futs[fut]
            try:
                results.append(fut.result())
            except Exception as e:  # noqa: BLE001
                print(f"FAILED {j}: {e}", flush=True)
    print(f"{len(results)}/{len(jobs)} done in {time.time()-t0:.1f}s", flush=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "secondary_qubits.json", "w") as f:
        json.dump(results, f)
