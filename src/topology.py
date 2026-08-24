"""IBM Eagle 127-qubit heavy-hex topology.

Pulls the real coupling map from Qiskit's FakeSherbrooke backend (a
127-qubit, heavy-hex-connectivity Eagle r3 device, same family/topology as
ibm_kyiv used in Kim et al. 2023) instead of hand-building the graph.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee


def heavy_hex_edges(n_qubits: int = 127) -> list[tuple[int, int]]:
    """Undirected edge list of the IBM Eagle heavy-hex coupling graph."""
    from qiskit_ibm_runtime.fake_provider import FakeSherbrooke

    backend = FakeSherbrooke()
    assert backend.num_qubits == n_qubits

    seen = set()
    edges = []
    for a, b in backend.coupling_map:
        key = (min(a, b), max(a, b))
        if key not in seen:
            seen.add(key)
            edges.append(key)
    return sorted(edges)


def adjacency_matrix(edges: list[tuple[int, int]], n_qubits: int = 127) -> sp.csr_matrix:
    rows = [a for a, b in edges] + [b for a, b in edges]
    cols = [b for a, b in edges] + [a for a, b in edges]
    data = np.ones(len(rows), dtype=np.int8)
    return sp.csr_matrix((data, (rows, cols)), shape=(n_qubits, n_qubits))


def rcm_ordering(edges: list[tuple[int, int]], n_qubits: int = 127) -> np.ndarray:
    """Reverse Cuthill-McKee ordering: a 1D qubit ordering that keeps
    heavy-hex-adjacent qubits close together in the chain, minimizing SWAP
    overhead when the MPS method applies a two-qubit gate between them."""
    adj = adjacency_matrix(edges, n_qubits)
    order = reverse_cuthill_mckee(adj, symmetric_mode=True)
    return np.asarray(order)


def bandwidth(edges: list[tuple[int, int]], order: np.ndarray) -> int:
    """Max |position difference| between any two chain-connected qubits under
    a given ordering -- a measure of how much SWAP overhead the ordering
    induces for an MPS simulator."""
    pos = np.empty(len(order), dtype=int)
    pos[order] = np.arange(len(order))
    return max(abs(int(pos[a]) - int(pos[b])) for a, b in edges)


if __name__ == "__main__":
    edges = heavy_hex_edges()
    print(f"n_qubits=127, n_edges={len(edges)}")
    print("degree histogram:", np.bincount(np.bincount([q for e in edges for q in e])))
    assert any(62 in e for e in edges), "qubit 62 (paper's observable) missing from graph"

    natural_order = np.arange(127)
    order = rcm_ordering(edges)
    print("bandwidth, natural order:", bandwidth(edges, natural_order))
    print("bandwidth, RCM order:    ", bandwidth(edges, order))
