"""Denser T=1..10 sweep at the 'modest' chi tier (16/32/64) across all 17
theta values -- launched after the coarse sweep showed the interesting
behavior (chi=32 vs chi=64 disagreement exceeding 2%) happens as early as
T=6 for some theta, making the coarse T grid (jumping 4->6->8) too sparse
to pin down T* precisely.
"""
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

from circuit import THETA_H_GRID
from mps_sim import run_mps_sweep_T
from topology import heavy_hex_edges

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
T_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
CHIS = [16, 32, 64]


def _job(theta_h, chi):
    edges = heavy_hex_edges()
    res = run_mps_sweep_T(edges, 127, theta_h, T_VALUES, 62, chi=chi)
    res["t_values"] = res["t_values"].tolist()
    res["expval"] = res["expval"].tolist()
    res["runtime_s"] = res["runtime_s"].tolist()
    res["n_lightcone_qubits"] = res["n_lightcone_qubits"].tolist()
    res["observable_qubit"] = 62
    return res


if __name__ == "__main__":
    jobs = [(th, c) for th in THETA_H_GRID for c in CHIS]
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=20) as ex:
        futs = {ex.submit(_job, th, c): (th, c) for th, c in jobs}
        for fut in as_completed(futs):
            th, c = futs[fut]
            try:
                results.append(fut.result())
                print(f"done theta={th:.4f} chi={c} ({len(results)}/{len(jobs)})", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"FAILED theta={th:.4f} chi={c}: {e}", flush=True)
    print(f"fine sweep: {len(results)}/{len(jobs)} runs in {time.time()-t0:.1f}s")
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "mps_fine_q62.json", "w") as f:
        json.dump(results, f)
