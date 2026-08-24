"""Fill in the gaps left by fine_sweep.py's crashes, with low concurrency
(observed to be far more stable than 16-24 concurrent Aer processes) and a
couple of retries per point before giving up."""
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

import numpy as np

from fine_sweep import CHIS, T_VALUES, _job
from topology import heavy_hex_edges  # noqa: F401  (imported for side effect / early failure)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
OUT_PATH = RESULTS_DIR / "mps_fine_q62.json"

if __name__ == "__main__":
    existing = json.loads(OUT_PATH.read_text())
    have = {(round(r["theta_h"], 4), r["chi"]) for r in existing}
    thetas = list(np.linspace(0, np.pi / 2, 17))
    missing = [(th, c) for th in thetas for c in CHIS if (round(th, 4), c) not in have]
    print(f"{len(missing)} missing points to retry", flush=True)

    remaining = missing
    for attempt in range(3):
        if not remaining:
            break
        print(f"--- attempt {attempt+1}, {len(remaining)} points, workers=3 ---", flush=True)
        failed = []
        with ProcessPoolExecutor(max_workers=3) as ex:
            futs = {ex.submit(_job, th, c): (th, c) for th, c in remaining}
            for fut in as_completed(futs):
                th, c = futs[fut]
                try:
                    existing.append(fut.result())
                    OUT_PATH.write_text(json.dumps(existing))
                    print(f"  ok theta={th:.4f} chi={c} ({len(existing)} total)", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"  FAILED theta={th:.4f} chi={c}: {e}", flush=True)
                    failed.append((th, c))
        remaining = failed

    print(f"done. {len(remaining)} points still missing after retries: {remaining}", flush=True)
