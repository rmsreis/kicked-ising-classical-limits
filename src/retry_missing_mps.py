"""One-off: fill in the handful of (theta, chi) points that crashed in the
process-pool MPS sweep (intermittent Aer multiprocessing instability), by
running them sequentially in a single process instead."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mps_sim import run_mps_sweep_T
from sweep import MPS_T_VALUES, RESULTS_DIR
from topology import heavy_hex_edges

MISSING = [
    (1.0799224746714913, 64),
    (1.1780972450961724, 64),
    (1.2762720155208536, 64),
    (1.3744467859455345, 64),
    (1.4726215563702154, 64),
    (1.5707963267948966, 16),
    (1.5707963267948966, 32),
    (1.5707963267948966, 64),
]

if __name__ == "__main__":
    edges = heavy_hex_edges()
    path = RESULTS_DIR / "mps_q62.json"
    existing = json.loads(path.read_text())

    for theta_h, chi in MISSING:
        print(f"running theta={theta_h:.4f} chi={chi}...", flush=True)
        res = run_mps_sweep_T(edges, 127, theta_h, MPS_T_VALUES, 62, chi=chi)
        res["t_values"] = res["t_values"].tolist()
        res["expval"] = res["expval"].tolist()
        res["runtime_s"] = res["runtime_s"].tolist()
        res["n_lightcone_qubits"] = res["n_lightcone_qubits"].tolist()
        res["observable_qubit"] = 62
        existing.append(res)
        path.write_text(json.dumps(existing))
        print(f"  done, saved ({len(existing)} total entries)", flush=True)
