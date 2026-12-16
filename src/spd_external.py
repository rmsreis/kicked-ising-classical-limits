"""
Run the sparse Pauli dynamics (SPD) code of Begusic, Gray and Chan on this
benchmark, so that a second, independently written truncation scheme can be
scored against the exact reference ladder.

SPD differs from src/pauli_prop.py in two ways: it drops every Pauli operator
whose coefficient is below a fixed threshold (no cap on the number of terms),
and it first absorbs the Clifford part of every rotation, so that the
remaining rotation angle never exceeds pi/4.

The code is not part of this repository (it is GPL-3.0). Clone
https://github.com/tbegusic/spd and pass its path:

    python src/spd_external.py --spd-path /path/to/spd --depths 5,6,7,8,9 \
        --thresholds 1e-3,3e-4,1e-4 --workers 6

The driver follows examples/IBMExamples.ipynb of that repository (Fig. 3e),
changing only the number of steps. Writes results/spd_external_q62.json
(resumable).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "spd_external_q62.json"
NQ, N_ZZ, QUBIT = 127, 144, 62


def run_point(spd_path: str, T: int, k: int, threshold: float, qubit: int = QUBIT) -> dict:
    sys.path.insert(0, spd_path)
    import numpy as np
    from qiskit.quantum_info import PauliList
    from spd.extras.HeavyHexUtils import coupling_list, extract_non_clifford, op_seq_layers, pauli_op_XYZ
    from spd.OperatorSequence import OperatorSequence
    from spd.SparsePauliDynamics import Simulation

    t0 = time.time()
    observable = PauliList([pauli_op_XYZ([[], [], [qubit]], NQ)])
    prep = op_seq_layers(T, coupling_list(), 0.0, NQ, N_ZZ)
    prep.reduce_clifford()
    ops = extract_non_clifford(prep)
    observable = prep.clifford_ops.apply_to_PauliList(observable)
    # SPD rotations are exp(-i c P), so c = theta_h / 2.
    c = k * math.pi / 64
    if k >= 9:
        # theta_h > pi/4: absorb a further Clifford rotation, leaving c - pi/4.
        prep = OperatorSequence(deepcopy(ops), [[1.5 * np.pi / 8] * NQ] * T)
        prep.reduce_clifford()
        ops = prep.ops
        observable = prep.clifford_ops.apply_to_PauliList(observable)
        c -= np.pi / 4
    seq = OperatorSequence(ops, [[c] * NQ] * T).to_sparse_pauli_list()
    t1 = time.time()
    sim = Simulation.from_pauli_list(observable[0], operator_sequence=seq, observable_coeffs=np.array([1.0]),
                                     threshold=threshold, progress_bar=False)
    expval = float(np.real(sim.run_circuit()))
    size = sim.observable.size
    n_paulis = int(size() if callable(size) else size)
    return {
        "T": T,
        "k": k,
        "theta_h": k * math.pi / 32,
        "threshold": threshold,
        "expval": expval,
        "n_paulis": n_paulis,
        "runtime_prep_s": t1 - t0,
        "runtime_s": time.time() - t1,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spd-path", required=True)
    ap.add_argument("--depths", default="5,6,7,8,9")
    ap.add_argument("--thresholds", default="1e-3")
    ap.add_argument("--angles", default=",".join(str(k) for k in range(17)))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--qubit", type=int, default=QUBIT)
    args = ap.parse_args()
    OUT = OUT.with_name(f"spd_external_q{args.qubit}.json")

    rows = json.loads(OUT.read_text()) if OUT.exists() else []
    done = {(r["T"], r["k"], r["threshold"]) for r in rows}
    jobs = [
        (T, k, thr)
        for thr in (float(x) for x in args.thresholds.split(","))
        for T in (int(x) for x in args.depths.split(","))
        for k in (int(x) for x in args.angles.split(","))
        if (T, k, thr) not in done
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_point, args.spd_path, *job, args.qubit) for job in jobs]
        for fut in as_completed(futures):
            r = fut.result()
            rows.append(r)
            OUT.write_text(json.dumps(rows, indent=1))
            print(f"T={r['T']} k={r['k']} thr={r['threshold']:g} expval={r['expval']:.10f} "
                  f"n={r['n_paulis']} ({r['runtime_s']:.1f}s)", flush=True)
