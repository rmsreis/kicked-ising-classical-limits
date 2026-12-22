"""Truncation-free reference for <Z_q> by splitting the circuit between the
Heisenberg and Schroedinger pictures.

For T = h + s Trotter steps, write

    <Z_q>(T) = <phi_s| O_h |phi_s>,

where O_h is Z_q propagated backward through the last h steps (sparse Pauli
propagation with no term cap and no coefficient threshold, so the Pauli
expansion is exact) and |phi_s> is the state after the first s steps (Aer's
matrix_product_state backend with a bond-dimension limit far above what the
state needs, so nothing is discarded; the realised bond dimension is read
back and reported). Neither half is truncated, which makes the result exact
up to floating-point error, and the answer must not depend on how T is split
between h and s. That independence is the check used here.

Each half is cheap where the full problem is not: h <= 4 gives at most a few
thousand Pauli strings, and s <= 4 gives a state of small bond dimension,
while the same T done in one picture needs either >10^6 strings or a bond
dimension beyond the chi <= 2048 sequences that had not converged at T = 6.

Usage: python hybrid_exact.py T [--splits h1,h2,...] [--angles i,j,...]
Writes results/hybrid_exact_T{T}_q62.json (resumable).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from qiskit_aer import AerSimulator

from circuit import THETA_H_GRID
from pauli_prop import PauliState, TruncationBudget, apply_rx_layer, apply_rzz_layer
from topology import heavy_hex_edges, rcm_ordering

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
NO_TRUNCATION = TruncationBudget(max_terms=2**62, coeff_threshold=0.0)
CHI_LIMIT = 16384  # far above the bond dimension an s<=4 state needs; checked per run


def heisenberg_operator(edges, theta_h: float, h: int, qubit: int | tuple[int, ...]) -> PauliState:
    """A Z product propagated backward through h Trotter steps, exactly."""
    state = PauliState.z_product(qubit if isinstance(qubit, tuple) else (qubit,))
    for _ in range(h):
        state, d1 = apply_rx_layer(state, theta_h, NO_TRUNCATION)
        state, d2 = apply_rzz_layer(state, edges, NO_TRUNCATION)
        # Merging identical strings can cancel coefficients, which registers
        # as "dropped" l1 mass even though no term was discarded; the term
        # cap and threshold are both inactive here by construction.
    return state


def operator_strings(state: PauliState):
    """(support qubits, ops[N, len(support)] with 0=I 1=X 2=Y 3=Z, coeffs)."""
    x = np.array([int(a) | (int(b) << 64) for a, b in zip(state.xlo, state.xhi)], dtype=object)
    z = np.array([int(a) | (int(b) << 64) for a, b in zip(state.zlo, state.zhi)], dtype=object)
    union = 0
    for v in x:
        union |= v
    for v in z:
        union |= v
    support = [q for q in range(127) if (union >> q) & 1]
    ops = np.zeros((len(state), len(support)), dtype=np.uint8)
    for col, q in enumerate(support):
        if q < 64:
            xb = (state.xlo >> np.uint64(q)) & np.uint64(1)
            zb = (state.zlo >> np.uint64(q)) & np.uint64(1)
        else:
            xb = (state.xhi >> np.uint64(q - 64)) & np.uint64(1)
            zb = (state.zhi >> np.uint64(q - 64)) & np.uint64(1)
        xb, zb = xb.astype(np.uint8), zb.astype(np.uint8)
        # x only -> X (1), x and z -> Y (2), z only -> Z (3)
        ops[:, col] = np.where(xb & zb, 2, np.where(xb, 1, np.where(zb, 3, 0)))
    return support, ops, np.asarray(state.coeff, dtype=np.float64)


def schroedinger_circuit(edges, theta_h: float, s: int, support: list[int]):
    """The first s Trotter steps, restricted to the gates that can affect an
    operator supported on `support` (its backward light cone). The RZZ layer
    of step 1 acts on |0...0> and only contributes a global phase, so it is
    dropped. Returns (circuit, physical qubit -> circuit position)."""
    nbrs: dict[int, set[int]] = {}
    for a, b in edges:
        nbrs.setdefault(a, set()).add(b)
        nbrs.setdefault(b, set()).add(a)
    # layers[j] = (rx qubits, rzz edges) for step j, built from the last step back
    active = set(support)
    layers = []
    for step in range(s, 0, -1):
        rx = sorted(active)
        if step == 1:
            layers.append((rx, []))
            break
        rzz = [(a, b) for a, b in edges if a in active or b in active]
        active = active | {q for a, b in rzz for q in (a, b)}
        layers.append((rx, rzz))
    layers.reverse()
    qubits = sorted(active)
    local = {q: i for i, q in enumerate(qubits)}
    sub_edges = [(local[a], local[b]) for a, b in edges if a in local and b in local]
    order = rcm_ordering(sub_edges, len(qubits))
    rank = np.empty(len(qubits), dtype=int)
    rank[order] = np.arange(len(qubits))
    pos_of = {q: int(rank[local[q]]) for q in qubits}

    from qiskit import QuantumCircuit

    from circuit import THETA_J

    qc = QuantumCircuit(len(qubits))
    for rx, rzz in layers:
        for a, b in rzz:
            qc.rzz(THETA_J, pos_of[a], pos_of[b])
        for q in rx:
            qc.rx(theta_h, pos_of[q])
    return qc, pos_of


def simulate_mps(qc, chi_limit: int = CHI_LIMIT, threads: int = 1):
    """Run the circuit on Aer's MPS backend and return site tensors
    A[j] of shape (2, chi_left, chi_right), with the Schmidt values to the
    right of each site absorbed, plus the bond dimensions."""
    sim = AerSimulator(
        method="matrix_product_state",
        matrix_product_state_max_bond_dimension=chi_limit,
        matrix_product_state_truncation_threshold=1e-16,
        max_parallel_threads=threads,
        mps_omp_threads=threads,
    )
    run = qc.copy()
    run.save_matrix_product_state(label="mps")
    gammas, lambdas = sim.run(run).result().data(0)["mps"]
    n = len(gammas)
    tensors = []
    for j, (g0, g1) in enumerate(gammas):
        a = np.stack([np.asarray(g0), np.asarray(g1)]).astype(np.complex128)
        if j < n - 1:
            a = a * np.asarray(lambdas[j], dtype=np.float64)[None, None, :]
        tensors.append(a)
    bonds = [len(lam) for lam in lambdas]
    return tensors, bonds


# <i'| sigma |i> as (i', i, value) triples for sigma = I, X, Y, Z
_PAULI_ELEMENTS = {
    0: [(0, 0, 1.0), (1, 1, 1.0)],
    1: [(0, 1, 1.0), (1, 0, 1.0)],
    2: [(0, 1, -1.0j), (1, 0, 1.0j)],
    3: [(0, 0, 1.0), (1, 1, -1.0)],
}


def _trie_environments(step, start_env, strings: np.ndarray) -> np.ndarray:
    """Contract every row of `strings` (unique, lexicographically sorted,
    one Pauli index per site in sweep order) starting from start_env, sharing
    each common prefix. step(depth, env) returns the four environments
    obtained by applying I, X, Y, Z at that depth (computed lazily)."""
    count, length = strings.shape
    out = None
    stack = [(0, start_env, 0, count)]
    while stack:
        depth, env, lo, hi = stack.pop()
        if depth == length:
            if out is None:
                out = np.empty((count,) + env.shape, dtype=np.complex128)
            out[lo] = env
            continue
        col = strings[lo:hi, depth]
        bounds = lo + np.flatnonzero(np.diff(col)) + 1
        starts = np.concatenate(([lo], bounds))
        ends = np.concatenate((bounds, [hi]))
        apply = step(depth, env)
        for st, en in zip(starts, ends):
            stack.append((depth + 1, apply(int(strings[st, depth])), int(st), int(en)))
    return out


def _unique_rows(a: np.ndarray):
    if a.shape[1] == 0:
        return np.zeros((1, 0), dtype=a.dtype), np.zeros(len(a), dtype=np.int64)
    u, inv = np.unique(a, axis=0, return_inverse=True)
    return u, inv.reshape(-1)


def _prefix_node_counts(a: np.ndarray) -> np.ndarray:
    """nodes[m] = number of trie nodes for the first m columns of a."""
    if a.shape[1] == 0:
        return np.zeros(1, dtype=np.int64)
    srt = a[np.lexsort(a.T[::-1])]
    diff = srt[1:] != srt[:-1]
    first = np.where(diff.any(axis=1), diff.argmax(axis=1), a.shape[1])
    uniq = 1 + np.cumsum(np.bincount(first, minlength=a.shape[1] + 1)[: a.shape[1]])
    return np.concatenate(([0], np.cumsum(uniq)))


def pauli_sum_expectation(tensors, site_ops: np.ndarray, coeffs: np.ndarray, memory_gb: float = 6.0) -> float:
    """<psi| sum_k c_k P_k |psi> for an MPS, where site_ops[k, j] is the
    Pauli (0..3) of string k on MPS site j.

    Meet in the middle: the strings are cut at one bond; environments are
    built once for each distinct left part and each distinct right part
    (sharing common prefixes within each side), then combined per string.
    Sites outside the span of all strings contribute fixed identity
    environments."""
    n = len(tensors)
    nz_cols = np.flatnonzero((site_ops != 0).any(axis=0))
    if len(nz_cols) == 0:
        return float(np.sum(coeffs))
    first, last = int(nz_cols[0]), int(nz_cols[-1]) + 1
    conj = [np.conj(a) for a in tensors]

    left_id = np.ones((1, 1), dtype=np.complex128)
    for j in range(first):
        a = tensors[j]
        left_id = sum(conj[j][i].T @ left_id @ a[i] for i in (0, 1))
    right_id = np.ones((1, 1), dtype=np.complex128)
    for j in range(n - 1, last - 1, -1):
        a = tensors[j]
        right_id = sum(conj[j][i] @ right_id @ a[i].T for i in (0, 1))

    span = site_ops[:, first:last]
    width = span.shape[1]
    # Choose the cut that minimises the number of trie nodes, weighted by the
    # cost of a contraction at each site, within the memory allowance.
    cost_site = np.array([tensors[first + j].shape[1] ** 2 * tensors[first + j].shape[2] for j in range(width)], float)
    left_nodes = np.diff(_prefix_node_counts(span))  # nodes added at each column
    right_nodes = np.diff(_prefix_node_counts(span[:, ::-1]))[::-1]
    best = None
    for m in range(width + 1):
        n_left = len(np.unique(span[:, :m], axis=0)) if m else 1
        n_right = len(np.unique(span[:, m:], axis=0)) if m < width else 1
        chi = tensors[first + m].shape[1] if m < width else tensors[first + m - 1].shape[2]
        if (n_left + n_right) * chi * chi * 16 / 1e9 > memory_gb:
            continue
        # left trie over columns [0, m): node counts for that prefix length
        lcost = float(np.sum(np.diff(_prefix_node_counts(span[:, :m])) * cost_site[:m])) if m else 0.0
        rcost = float(np.sum(np.diff(_prefix_node_counts(span[:, m:][:, ::-1])) * cost_site[m:][::-1])) if m < width else 0.0
        if best is None or lcost + rcost < best[0]:
            best = (lcost + rcost, m)
    if best is None:
        raise MemoryError("no cut fits the memory allowance; raise memory_gb")
    m = best[1]

    def left_step(depth, env):
        j = first + depth
        a = tensors[j]
        half = (env @ a[0], env @ a[1])

        def apply(op):
            acc = None
            for ip, i, val in _PAULI_ELEMENTS[op]:
                term = conj[j][ip].T @ half[i]
                acc = val * term if acc is None else acc + val * term
            return acc

        return apply

    def right_step(depth, env):
        j = last - 1 - depth
        a = tensors[j]
        half = (env @ a[0].T, env @ a[1].T)

        def apply(op):
            acc = None
            for ip, i, val in _PAULI_ELEMENTS[op]:
                term = conj[j][ip] @ half[i]
                acc = val * term if acc is None else acc + val * term
            return acc

        return apply

    left_u, left_inv = _unique_rows(span[:, :m])
    right_u, right_inv = _unique_rows(span[:, m:][:, ::-1])
    left_env = _trie_environments(left_step, left_id, left_u) if m else left_id[None]
    right_env = _trie_environments(right_step, right_id, right_u) if m < width else right_id[None]

    total = 0.0 + 0.0j
    # Group by left part so each left environment is combined with the
    # coefficient-weighted sum of its right environments.
    order = np.argsort(left_inv, kind="stable")
    bounds = np.flatnonzero(np.diff(left_inv[order])) + 1
    for grp in np.split(order, bounds):
        weighted = np.tensordot(coeffs[grp], right_env[right_inv[grp]], axes=(0, 0))
        total += np.sum(left_env[left_inv[grp[0]]] * weighted)
    return float(np.real(total))


def hybrid_expectation(
    edges, theta_h: float, h: int, s: int, qubit: int | tuple[int, ...] = 62,
    chi_limit: int = CHI_LIMIT, threads: int = 1
) -> dict:
    t0 = time.time()
    op_state = heisenberg_operator(edges, theta_h, h, qubit)
    support, ops, coeffs = operator_strings(op_state)
    t1 = time.time()
    qc, pos_of = schroedinger_circuit(edges, theta_h, s, support)
    tensors, bonds = simulate_mps(qc, chi_limit, threads)
    t2 = time.time()
    site_ops = np.zeros((len(coeffs), qc.num_qubits), dtype=np.uint8)
    for col, q in enumerate(support):
        site_ops[:, pos_of[q]] = ops[:, col]
    expval = pauli_sum_expectation(tensors, site_ops, coeffs)
    t3 = time.time()
    max_bond = max(bonds, default=1)
    return {
        "theta_h": float(theta_h),
        "T": h + s,
        "h": h,
        "s": s,
        "expval": expval,
        "n_pauli_terms": len(coeffs),
        "max_bond_dimension": int(max_bond),
        "chi_limit": chi_limit,
        "bond_limit_reached": bool(max_bond >= chi_limit),
        "n_qubits": qc.num_qubits,
        "runtime_s": t3 - t0,
        "runtime_heisenberg_s": t1 - t0,
        "runtime_mps_s": t2 - t1,
        "runtime_expectation_s": t3 - t2,
    }


if __name__ == "__main__":
    args = sys.argv[1:]
    thetas = [float(t) for t in THETA_H_GRID]
    splits = None
    if "--angles" in args:
        k = args.index("--angles")
        thetas = [thetas[int(i)] for i in args[k + 1].split(",")]
        args = args[:k] + args[k + 2:]
    if "--splits" in args:
        k = args.index("--splits")
        splits = [int(i) for i in args[k + 1].split(",")]
        args = args[:k] + args[k + 2:]
    T = int(args[0])
    if splits is None:
        splits = [h for h in (2, 3, 4) if 0 < h < T]
    out = RESULTS_DIR / f"hybrid_exact_T{T}_q62.json"
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {(round(r["theta_h"], 4), r["h"]) for r in rows}
    edges = heavy_hex_edges()
    for h in splits:
        for theta_h in thetas:
            if (round(theta_h, 4), h) in done:
                continue
            r = hybrid_expectation(edges, theta_h, h, T - h)
            # Re-read before appending so that parallel runs on disjoint angles do not overwrite each other.
            rows = json.loads(out.read_text()) if out.exists() else []
            rows.append(r)
            out.write_text(json.dumps(rows, indent=1))
            print(
                f"T={T} h={h} s={T - h} theta={theta_h:.4f} expval={r['expval']:.10f} "
                f"terms={r['n_pauli_terms']} max_bond={r['max_bond_dimension']} ({r['runtime_s']:.1f}s)",
                flush=True,
            )
