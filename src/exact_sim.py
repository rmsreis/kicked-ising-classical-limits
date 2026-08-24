"""Exact, light-cone-restricted statevector validation on the real 127-qubit
heavy-hex topology. Because the circuit is local (RZZ only couples graph
neighbors, RX is on-site) and starts from the product state |0...0>, the
expectation value <Z_q> after T Trotter steps depends only on the induced
subgraph on qubits within graph distance <=T of q -- everything outside that
causal cone factors out exactly. This matches the "light-cone-optimized"
verification approach used in Kim et al. 2023 and the follow-up literature,
and lets us brute-force-check both from-scratch methods against ground
truth on the real topology (not just small toy graphs) up to about T=5
(lightcone ~31 qubits) before it becomes classically intractable to verify
exactly.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Statevector, StabilizerState

from circuit import THETA_J


def lightcone_qubits(edges: list[tuple[int, int]], observable_qubit: int, n_steps: int) -> list[int]:
    G = nx.Graph()
    G.add_edges_from(edges)
    dist = nx.single_source_shortest_path_length(G, observable_qubit, cutoff=n_steps)
    return sorted(dist.keys())


def exact_expectation(
    edges: list[tuple[int, int]], theta_h: float, n_steps: int, observable_qubit: int
) -> dict:
    """Returns exact <Z_observable_qubit> after every step 0..n_steps, using
    only the light-cone-restricted subcircuit (exact for all such steps)."""
    qubits = lightcone_qubits(edges, observable_qubit, n_steps)
    local_idx = {q: i for i, q in enumerate(qubits)}
    n = len(qubits)
    sub_edges = [(local_idx[a], local_idx[b]) for a, b in edges if a in local_idx and b in local_idx]
    obs_local = local_idx[observable_qubit]

    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n)
    label = ["I"] * n
    label[obs_local] = "Z"
    op = SparsePauliOp("".join(reversed(label)))

    expvals = np.zeros(n_steps + 1)
    expvals[0] = 1.0
    sv = Statevector.from_label("0" * n)
    for t in range(1, n_steps + 1):
        step = QuantumCircuit(n)
        for a, b in sub_edges:
            step.rzz(THETA_J, a, b)
        for q in range(n):
            step.rx(theta_h, q)
        sv = sv.evolve(step)
        expvals[t] = np.real(sv.expectation_value(op))

    return {"n_lightcone_qubits": n, "expval": expvals}


def stabilizer_expectation_full_device(
    edges: list[tuple[int, int]], theta_h: float, n_steps: int, observable_qubit: int, n_qubits: int = 127
) -> float:
    """Exact <Z_observable_qubit> at theta_h in {0, pi/2} (both Clifford
    points, since RZZ(theta_J) is already fixed-Clifford there) using
    polynomial-time stabilizer simulation on the *full* device -- no
    light-cone restriction needed, and no truncation of any kind, so this
    is exact for arbitrarily large T. Used as ground truth at the two
    interior-grid endpoints where Aer's MPS method proved unreliable (see
    fine_sweep_retry.py log) and where Pauli propagation converges
    trivially anyway, but this is strictly exact rather than converged."""
    qc = QuantumCircuit(n_qubits)
    for _ in range(n_steps):
        for a, b in edges:
            qc.rzz(THETA_J, a, b)
        for q in range(n_qubits):
            qc.rx(theta_h, q)
    state = StabilizerState(Clifford(qc))
    label = ["I"] * n_qubits
    label[observable_qubit] = "Z"
    return float(np.real(state.expectation_value(Pauli("".join(reversed(label))))))
