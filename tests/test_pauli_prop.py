"""Correctness tests: exact-mode (no truncation) sparse Pauli propagation
must match brute-force statevector simulation exactly, and the RZZ Clifford
lookup table must match Qiskit's own gate matrix independently."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pauli_prop import (  # noqa: E402
    N_QUBITS as _N_QUBITS_FULL,
    TruncationBudget,
    _RZZ_TABLE_LABELS,
    apply_rx_layer,
    apply_rzz_layer,
    expectation_on_zero_state,
    PauliState,
    run_pauli_propagation,
)
from circuit import THETA_J  # noqa: E402


EXACT_BUDGET = TruncationBudget(max_terms=10**8, coeff_threshold=0.0)


def exact_statevector_expectation(edges, n_qubits, theta_h, n_steps, observable_qubit):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector, SparsePauliOp

    qc = QuantumCircuit(n_qubits)
    for _ in range(n_steps):
        for a, b in edges:
            qc.rzz(THETA_J, a, b)
        for q in range(n_qubits):
            qc.rx(theta_h, q)
    sv = Statevector.from_instruction(qc)
    label = ["I"] * n_qubits
    label[observable_qubit] = "Z"
    op = SparsePauliOp("".join(reversed(label)))
    return float(np.real(sv.expectation_value(op)))


def small_ring_edges(n):
    return [(i, (i + 1) % n) for i in range(n)]


def small_heavy_hex_like_edges():
    # a small subgraph mimicking heavy-hex-style degree (mix of degree-2/3 nodes)
    return [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 3)]


@pytest.mark.parametrize("theta_h", [0.0, 0.1, np.pi / 8, np.pi / 4, np.pi / 3, np.pi / 2])
@pytest.mark.parametrize("n_steps", [1, 2, 4])
def test_ring_matches_exact(theta_h, n_steps):
    n = 7
    edges = small_ring_edges(n)
    obs_qubit = 2
    exact = exact_statevector_expectation(edges, n, theta_h, n_steps, obs_qubit)
    result = run_pauli_propagation(edges, theta_h, n_steps, obs_qubit, EXACT_BUDGET)
    got = result["expval"][n_steps]
    assert got == pytest.approx(exact, abs=1e-8)


@pytest.mark.parametrize("theta_h", [0.05, np.pi / 6, np.pi / 2])
@pytest.mark.parametrize("n_steps", [1, 3, 5])
def test_heavy_hex_like_matches_exact(theta_h, n_steps):
    edges = small_heavy_hex_like_edges()
    n = 7
    obs_qubit = 3  # a degree-3 node
    exact = exact_statevector_expectation(edges, n, theta_h, n_steps, obs_qubit)
    result = run_pauli_propagation(edges, theta_h, n_steps, obs_qubit, EXACT_BUDGET)
    got = result["expval"][n_steps]
    assert got == pytest.approx(exact, abs=1e-8)


def test_all_steps_along_the_way_match():
    """The snapshot-at-every-step readout must equal independently
    re-simulating from scratch at each T."""
    edges = small_heavy_hex_like_edges()
    n = 7
    obs_qubit = 0
    theta_h = 0.42
    result = run_pauli_propagation(edges, theta_h, 5, obs_qubit, EXACT_BUDGET)
    for t in range(1, 6):
        exact = exact_statevector_expectation(edges, n, theta_h, t, obs_qubit)
        assert result["expval"][t] == pytest.approx(exact, abs=1e-8)


def test_rzz_clifford_table_matches_qiskit():
    """Independently re-derive the RZZ(theta_J) conjugation table from
    Qiskit's gate matrix and check it matches the hardcoded table used by
    the propagation engine (guards against transcription errors)."""
    from qiskit.circuit.library import RZZGate
    from qiskit.quantum_info import Operator

    I = np.eye(2)
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.array([[1, 0], [0, -1]])
    paulis = {"I": I, "X": X, "Y": Y, "Z": Z}

    U = Operator(RZZGate(THETA_J)).data
    for a, b in itertools.product("IXYZ", repeat=2):
        P = np.kron(paulis[a], paulis[b])
        Pconj = U.conj().T @ P @ U
        found = None
        for a2, b2 in itertools.product("IXYZ", repeat=2):
            Q = np.kron(paulis[a2], paulis[b2])
            c = np.trace(Q.conj().T @ Pconj) / 4
            if abs(c) > 1e-9:
                assert found is None, "RZZ(theta_J) is not Clifford at this angle"
                found = (a2, b2, c.real)
        expected = _RZZ_TABLE_LABELS[(a, b)]
        assert found[0] == expected[0] and found[1] == expected[1]
        assert found[2] == pytest.approx(expected[2], abs=1e-9)


def test_truncation_never_increases_magnitude_and_reduces_terms():
    """Sanity check on the truncation budget knob: a small budget must not
    exceed max_terms and should yield an expectation value within the
    dropped-mass error bound of the exact (untruncated) answer."""
    edges = small_heavy_hex_like_edges()
    n = 7
    obs_qubit = 1
    theta_h = np.pi / 2  # hardest angle, most branching
    n_steps = 6

    exact = exact_statevector_expectation(edges, n, theta_h, n_steps, obs_qubit)
    tight_budget = TruncationBudget(max_terms=200, coeff_threshold=1e-6)
    result = run_pauli_propagation(edges, theta_h, n_steps, obs_qubit, tight_budget)

    assert result["n_terms"][-1] <= tight_budget.max_terms
    # error should be well within the accumulated dropped-coefficient mass
    # (a loose but valid upper bound on operator-norm-induced error)
    err = abs(result["expval"][-1] - exact)
    assert err <= result["dropped_mass"][-1] + 1e-9
