"""Shared definition of the kicked-Ising Floquet circuit.

One Trotter step = Clifford RZZ(theta_J = -pi/2) on every heavy-hex edge,
then RX(theta_h) on every qubit. This matches Kim et al. 2023 (Nature 618,
500), confirmed via the paper text: theta_J = -2*J*dt = -pi/2 (fixed,
Clifford), theta_h = 2*h*dt swept over [0, pi/2] in the paper's figures.

theta_J is a *global* constant of the model (fixed at the Clifford point);
theta_h is "the RX angle" referred to throughout as the free parameter we
sweep.
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

THETA_J = -np.pi / 2  # fixed Clifford RZZ angle
THETA_H_GRID = np.linspace(0, np.pi / 2, 17)  # paper's sweep: 0..pi/2 step pi/32


def build_trotter_circuit(
    edges: list[tuple[int, int]],
    n_qubits: int,
    theta_h: float,
    n_steps: int,
    qubit_order: np.ndarray | None = None,
) -> QuantumCircuit:
    """Build the circuit; if qubit_order is given, apply gates using the
    *physical* qubit indices but on a circuit whose qubit-index-to-position
    mapping follows qubit_order (position i holds physical qubit
    qubit_order[i]) -- this is what Aer's MPS backend needs to see
    RCM-adjacent qubits at nearby circuit-qubit indices to keep swap
    overhead low. Pass qubit_order=None for the natural (identity) mapping.
    """
    n = n_qubits
    if qubit_order is None:
        qubit_order = np.arange(n)
    pos_of = np.empty(n, dtype=int)
    pos_of[qubit_order] = np.arange(n)

    qc = QuantumCircuit(n)
    for _ in range(n_steps):
        for a, b in edges:
            qc.rzz(THETA_J, int(pos_of[a]), int(pos_of[b]))
        for q in range(n):
            qc.rx(theta_h, int(pos_of[q]))
    return qc


def physical_to_position(n_qubits: int, qubit_order: np.ndarray | None = None) -> np.ndarray:
    """pos_of[physical_qubit] -> circuit position, matching the mapping
    build_trotter_circuit uses internally. Needed by callers that attach
    their own instructions (e.g. save_expectation_value) at a specific
    physical qubit after building the circuit with a given qubit_order."""
    if qubit_order is None:
        return np.arange(n_qubits)
    pos_of = np.empty(n_qubits, dtype=int)
    pos_of[qubit_order] = np.arange(n_qubits)
    return pos_of
