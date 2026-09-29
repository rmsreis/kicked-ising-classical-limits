"""Local high-bond-dimension MPS convergence check on the full angle grid.

Usage: python local_chi_convergence.py T chi1 chi2 ... [--angles i,j,...]
where --angles restricts to those THETA_H_GRID indices. Writes
results/local_mps_T{T}_convergence_q62.json and resumes from it if present,
so an interrupted run can be restarted."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from circuit import THETA_H_GRID
from mps_sim import run_mps_point
from topology import heavy_hex_edges

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

if __name__ == "__main__":
    args = sys.argv[1:]
    thetas = [float(t) for t in THETA_H_GRID]
    if "--angles" in args:
        k = args.index("--angles")
        thetas = [thetas[int(i)] for i in args[k + 1].split(",")]
        args = args[:k] + args[k + 2:]
    T = int(args[0])
    chis = [int(c) for c in args[1:]]
    out = RESULTS_DIR / f"local_mps_T{T}_convergence_q62.json"
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {(round(r["theta_h"], 4), r["chi"]) for r in rows}
    edges = heavy_hex_edges()
    for chi in chis:
        for theta_h in thetas:
            if (round(theta_h, 4), chi) in done:
                continue
            t0 = time.time()
            r = run_mps_point(edges, 127, theta_h, T, 62, chi=chi)
            rows.append({"theta_h": theta_h, "T": T, "chi": chi, "expval": float(r["expval"]), "runtime_s": time.time() - t0})
            out.write_text(json.dumps(rows, indent=1))
            print(f"T={T} chi={chi} theta={theta_h:.4f} expval={r['expval']:.6f} ({time.time() - t0:.1f}s)", flush=True)
