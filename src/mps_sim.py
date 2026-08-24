"""Matrix Product State simulation of the same Trotter circuit, using
Qiskit Aer's built-in matrix_product_state backend (bounded bond dimension
chi) rather than a hand-rolled tensor-network engine. This is the
"Method B" cross-check for the from-scratch sparse Pauli propagation engine
in pauli_prop.py -- reuses a well-tested existing tool instead of
reimplementing tensor-network contraction.

Two implementation notes discovered while validating against exact
light-cone-restricted statevector simulation (see exact_sim.py):

1. Inserting multiple `save_expectation_value` calls at increasing depth in
   a single circuit (to recover the whole T-sweep from one execution, the
   way run_pauli_propagation does internally) silently corrupts results for
   the `matrix_product_state` method in this qiskit-aer version -- confirmed
   by comparing against exact statevector on the real topology: a T=1 result
   read back this way was off by >1000x. The safe, verified-correct pattern
   is exactly one `save_expectation_value` at the very end of each circuit,
   so each T requires its own circuit execution.

2. Because the circuit is local and starts from |0...0>, <Z_q> after T
   steps only depends on the induced subgraph within graph-distance T of q
   (see exact_sim.lightcone_qubits) -- restricting to it is *exact*, not an
   approximation, and is far cheaper than simulating all 127 qubits for
   small/medium T (the lightcone only reaches the full device around T~14
   on this topology). Both methods should be given the same restriction so
   resource comparisons are apples-to-apples; run_mps applies it by default.
"""
from __future__ import annotations

import time

import numpy as np
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator

from circuit import build_trotter_circuit, physical_to_position
from exact_sim import lightcone_qubits
from topology import rcm_ordering


def restricted_circuit_and_obs(
    edges: list[tuple[int, int]],
    n_qubits: int,
    theta_h: float,
    n_steps: int,
    observable_qubit: int,
    restrict_lightcone: bool = True,
):
    """Light-cone-restrict (exact, see module docstring) and RCM-reorder,
    returning (gate-only circuit, qubit count, local index of the
    observable qubit). Shared by the local Aer path and the BlueQubit
    submission path so both hit the identical circuit."""
    if restrict_lightcone:
        qubits = lightcone_qubits(edges, observable_qubit, n_steps)
        local_idx = {q: i for i, q in enumerate(qubits)}
        n = len(qubits)
        sub_edges = [(local_idx[a], local_idx[b]) for a, b in edges if a in local_idx and b in local_idx]
        obs_local = local_idx[observable_qubit]
        if n > 2:
            order = rcm_ordering(sub_edges, n)
            pos_of = np.empty(n, dtype=int)
            pos_of[order] = np.arange(n)
            sub_edges = [(int(pos_of[a]), int(pos_of[b])) for a, b in sub_edges]
            obs_local = int(pos_of[obs_local])
    else:
        n, sub_edges, obs_local = n_qubits, edges, observable_qubit

    qc = build_trotter_circuit(sub_edges, n, theta_h, n_steps)
    return qc, n, obs_local


def _build_single_shot_circuit(
    edges: list[tuple[int, int]], n_qubits: int, theta_h: float, n_steps: int, observable_qubit: int
):
    qc = build_trotter_circuit(edges, n_qubits, theta_h, n_steps)
    qc.save_expectation_value(SparsePauliOp("Z"), qubits=[observable_qubit], label="z")
    return qc


def run_mps_point(
    edges: list[tuple[int, int]],
    n_qubits: int,
    theta_h: float,
    n_steps: int,
    observable_qubit: int,
    chi: int,
    truncation_threshold: float = 1e-16,
    restrict_lightcone: bool = True,
) -> dict:
    """One (theta, T, chi) point: <Z_observable_qubit> after n_steps."""
    sub_qc, n, obs_local = restricted_circuit_and_obs(
        edges, n_qubits, theta_h, n_steps, observable_qubit, restrict_lightcone
    )
    qc = sub_qc.copy()
    qc.save_expectation_value(SparsePauliOp("Z"), qubits=[obs_local], label="z")
    sim = AerSimulator(
        method="matrix_product_state",
        matrix_product_state_max_bond_dimension=chi,
        matrix_product_state_truncation_threshold=truncation_threshold,
        max_parallel_threads=1,
        mps_omp_threads=1,
    )
    t0 = time.time()
    result = sim.run(qc).result()
    dt = time.time() - t0

    return {
        "theta_h": theta_h,
        "n_steps": n_steps,
        "chi": chi,
        "expval": float(np.real(result.data(0)["z"])),
        "runtime_s": dt,
        "n_lightcone_qubits": n,
    }


def run_mps_sweep_T(
    edges: list[tuple[int, int]],
    n_qubits: int,
    theta_h: float,
    t_values: list[int],
    observable_qubit: int,
    chi: int,
    **kwargs,
) -> dict:
    """Sweep several T values (each its own circuit execution -- see module
    docstring for why they can't share one multi-snapshot run for MPS)."""
    expvals, runtimes, lc_sizes = [], [], []
    for T in t_values:
        r = run_mps_point(edges, n_qubits, theta_h, T, observable_qubit, chi, **kwargs)
        expvals.append(r["expval"])
        runtimes.append(r["runtime_s"])
        lc_sizes.append(r["n_lightcone_qubits"])
    return {
        "theta_h": theta_h,
        "chi": chi,
        "t_values": np.array(t_values),
        "expval": np.array(expvals),
        "runtime_s": np.array(runtimes),
        "n_lightcone_qubits": np.array(lc_sizes),
    }
