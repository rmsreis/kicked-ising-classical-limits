"""Exact <Z_q> by splitting the circuit between an untruncated Pauli expansion
and exact tensor-network contraction.

For T = h + s Trotter steps,

    <Z_q>(T) = sum_P c_P <phi_s| P |phi_s>,

where sum_P c_P P is Z_q propagated backward through the last h steps with
no truncation (as in hybrid_exact.py) and |phi_s> is the state after the
first s steps. Each term is one closed tensor network: only the gates in the
backward light cone of the support of P are kept, the diagonal RZZ gates are
written as two-index factors on shared (hyper) indices, and the network is
contracted exactly with a cotengra contraction tree. Nothing is truncated,
so the result is exact up to floating-point error.

The network for a term depends only on s and on the set of qubits where P is
not the identity, so one contraction tree is searched per distinct support
and reused for every string with that support.

Needs cotengra (and kahypar for the path search), which are not among the
dependencies of the rest of the repository:

    python -m venv --system-site-packages .venv-tn
    .venv-tn/bin/pip install cotengra cotengrust kahypar autoray

Usage: python tn_exact.py T --h H [--angles i,j,...] [--workers N] [--repeats R] [--qubit Q]
       python tn_exact.py T --h H --rehearse   (cost estimate only)
Writes results/tn_exact_T{T}_q{Q}.json; per-support partial sums are kept in
results/tn_work/ so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from circuit import THETA_J
from topology import heavy_hex_edges

RESULTS = Path(__file__).resolve().parents[1] / "results"
WORK = RESULTS / "tn_work"
QUBIT = 62
TARGET_WIDTH = 27  # log2 of the largest intermediate tensor (2 GB in complex128); wider trees are sliced

PAULI = {
    1: np.array([[0, 1], [1, 0]], dtype=complex),
    2: np.array([[0, -1j], [1j, 0]], dtype=complex),
    3: np.array([[1, 0], [0, -1]], dtype=complex),
}


def light_cone(where, s: int, nbrs) -> list[set]:
    """active[t] for t = 0..s: qubits whose state after step t matters."""
    active = [set() for _ in range(s + 1)]
    active[s] = set(where)
    for t in range(s, 0, -1):
        grown = set(active[t])
        for q in active[t]:
            grown.update(nbrs[q])
        active[t - 1] = grown
    return active


def network_structure(where, s: int, edges, nbrs):
    """Index structure of <phi_s|P|phi_s> for a string supported on `where`.

    Returns (inputs, kinds): inputs[i] is the tuple of index names of tensor
    i, kinds[i] says which array goes there. The structure does not depend
    on theta_h or on which Pauli sits at each site of `where`.
    """
    where = set(where)
    active = light_cone(where, s, nbrs)
    last = {q: max(t for t in range(s + 1) if q in active[t]) for q in active[0]}

    def idx(q, t, side):
        if t == last[q] and q not in where:
            return f"{q}_{t}"  # ket and bra meet here: one shared index
        return f"{q}_{t}{side}"

    inputs, kinds = [], []
    # Step 1: the RZZ layer acts on |0...0> and only contributes a phase that
    # cancels between ket and bra, so the network starts from RX|0>.
    for q in sorted(active[1]):
        for side in "kb":
            inputs.append((idx(q, 1, side),))
            kinds.append(("v", side))
    for t in range(2, s + 1):
        for a, b in edges:
            if a in active[t] or b in active[t]:
                for side in "kb":
                    inputs.append((idx(a, t - 1, side), idx(b, t - 1, side)))
                    kinds.append(("zz", side))
        for q in sorted(active[t]):
            for side in "kb":
                inputs.append((idx(q, t, side), idx(q, t - 1, side)))
                kinds.append(("rx", side))
    for q in sorted(where):
        inputs.append((idx(q, s, "b"), idx(q, s, "k")))
        kinds.append(("p", q))
    return inputs, kinds


def gate_arrays(theta_h: float) -> dict:
    c, sn = math.cos(theta_h / 2), math.sin(theta_h / 2)
    rx = np.array([[c, -1j * sn], [-1j * sn, c]], dtype=complex)
    z = np.array([1.0, -1.0])
    zz = np.exp(-1j * THETA_J / 2 * np.outer(z, z))
    v = rx[:, 0].copy()
    return {("v", "k"): v, ("v", "b"): v.conj(), ("zz", "k"): zz, ("zz", "b"): zz.conj(),
            ("rx", "k"): rx, ("rx", "b"): rx.conj()}


def best_tree(where, s: int, inputs, repeats: int, rounds: int = 4):
    """Contraction tree for one support, sliced to fit TARGET_WIDTH.

    The tree depends only on (s, where), so the best one found so far is
    kept on disk and reused for every angle. Several independent searches
    are run and the cheapest after slicing wins, because slicing can change
    which tree is best.
    """
    import pickle

    import cotengra as ctg

    path = WORK / "trees" / f"s{s}_{'-'.join(map(str, where))}.pkl"
    cached = pickle.loads(path.read_bytes()) if path.exists() else None
    if cached is not None and cached["repeats"] >= repeats:
        return cached["tree"], cached["width"], cached["log10_flops"]
    size_dict = {ix: 2 for term in inputs for ix in term}
    best = None if cached is None else (cached["tree"], cached["width"], cached["log10_flops"])
    for _ in range(rounds):
        opt = ctg.HyperOptimizer(methods=["kahypar", "greedy"], max_repeats=max(repeats // rounds, 1),
                                 minimize="flops", parallel=False, progbar=False)
        tree = ctg.array_contract_tree(inputs, (), size_dict=size_dict, optimize=opt)
        width = tree.contraction_width()
        if width > TARGET_WIDTH:
            # Sum over a few indices explicitly so that every piece fits in memory.
            tree.slice_and_reconfigure_(target_size=2**TARGET_WIDTH)
        cost = math.log10(max(tree.contraction_cost(), 1.0))
        if best is None or cost < best[2]:
            best = (tree, width, cost)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"tree": best[0], "width": best[1], "log10_flops": best[2], "repeats": repeats}))
    return best


def group_task(args):
    """One support: search a tree, then contract every string on it at every angle."""
    where, s, rows, coeffs_by_angle, thetas, repeats, rehearse = args
    edges = heavy_hex_edges(127)
    nbrs = defaultdict(set)
    for a, b in edges:
        nbrs[a].add(b)
        nbrs[b].add(a)
    t0 = time.time()
    inputs, kinds = network_structure(where, s, edges, nbrs)
    tree, width, cost = best_tree(where, s, inputs, repeats)
    out = {"where": list(where), "n_strings": len(rows), "tensors": len(inputs), "width": width,
           "log10_flops": cost, "n_slices": tree.nslices, "search_s": time.time() - t0}
    if rehearse:
        return out
    t0 = time.time()
    sums = []
    for theta, coeffs in zip(thetas, coeffs_by_angle):
        g = gate_arrays(theta)
        total = 0.0
        for row, c in zip(rows, coeffs):
            ops = dict(zip(sorted(where), row))
            arrays = [PAULI[ops[k[1]]] if k[0] == "p" else g[k] for k in kinds]
            val = complex(tree.contract(arrays))
            total += c * val.real
        sums.append(total)
    out.update(sums=sums, contract_s=time.time() - t0)
    return out


def expansions(h: int, angle_idx: list[int], qubit: int = QUBIT):
    """Group the strings of the h-step Heisenberg operator by support.

    Returns {support tuple: (rows, [coeff array per angle])}. The set of
    strings is the same at every interior angle; only coefficients change.
    """
    from hybrid_exact import heisenberg_operator, operator_strings

    edges = heavy_hex_edges(127)
    per_angle = []
    for k in angle_idx:
        sup, ops, co = operator_strings(heisenberg_operator(edges, k * math.pi / 32, h, qubit))
        per_angle.append({tuple((q, int(o)) for q, o in zip(sup, row) if o): c for row, c in zip(ops, co)})
    keys = sorted(set().union(*[set(d) for d in per_angle]))
    groups: dict = {}
    for key in keys:
        where = tuple(q for q, _ in key)
        rows, coeffs = groups.setdefault(where, ([], [[] for _ in angle_idx]))
        rows.append(tuple(o for _, o in key))
        for j, d in enumerate(per_angle):
            coeffs[j].append(d.get(key, 0.0))
    return groups


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("T", type=int)
    ap.add_argument("--h", type=int, required=True, help="Heisenberg steps; the other T-h are contracted")
    ap.add_argument("--angles", default=",".join(str(k) for k in range(1, 16)))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=16)
    ap.add_argument("--rehearse", action="store_true")
    ap.add_argument("--qubit", type=int, default=QUBIT, help="measured qubit (default 62)")
    ap.add_argument("--sample", type=int, default=0, help="rehearse only this many supports (largest first)")
    a = ap.parse_args()
    s = a.T - a.h
    angle_idx = [int(x) for x in a.angles.split(",")]
    thetas = [k * math.pi / 32 for k in angle_idx]
    all_angles = angle_idx
    for k_one in ([all_angles] if a.rehearse else [[k] for k in all_angles]):
        angle_idx = k_one
        thetas = [k * math.pi / 32 for k in angle_idx]
        groups = expansions(a.h, angle_idx, a.qubit)
        n_strings = sum(len(r) for r, _ in groups.values())
        print(f"T={a.T} split ({a.h},{s}): {n_strings} strings on {len(groups)} supports, {len(angle_idx)} angles", flush=True)

        WORK.mkdir(parents=True, exist_ok=True)
        tag = "" if a.qubit == QUBIT else f"q{a.qubit}_"
        work = WORK / f"{tag}T{a.T}_h{a.h}_angles{'-'.join(map(str, angle_idx))}.jsonl"
        done = {}
        if work.exists() and not a.rehearse:
            for line in work.read_text().splitlines():
                r = json.loads(line)
                done[tuple(r["where"])] = r
        order = sorted(groups, key=lambda w: -len(w))
        if a.sample:
            order = order[: a.sample]
        todo = [w for w in order if w not in done]
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(group_task, (w, s, groups[w][0], groups[w][1], thetas, a.repeats, a.rehearse)) for w in todo]
            for n, f in enumerate(as_completed(futs), 1):
                r = f.result()
                done[tuple(r["where"])] = r
                if not a.rehearse:
                    with open(work, "a") as fh:
                        fh.write(json.dumps(r) + "\n")
                if n % 20 == 0 or n == len(futs):
                    print(f"  {n}/{len(futs)} supports, {time.time() - t0:.0f}s", flush=True)
        res = [done[w] for w in order]
        flops = sum(r["n_strings"] * 10 ** r["log10_flops"] for r in res) * (1 if a.rehearse else len(angle_idx))
        print(f"max unsliced width {max(r['width'] for r in res):.0f}, max log10 flops per string "
              f"{max(r['log10_flops'] for r in res):.2f}, log10 total flops "
              f"{'per angle ' if a.rehearse else ''}{math.log10(flops):.2f}", flush=True)
        if not a.rehearse:
            out_path = RESULTS / f"tn_exact_T{a.T}_q{a.qubit}.json"
            records = json.loads(out_path.read_text()) if out_path.exists() else []
            for j, k in enumerate(angle_idx):
                val = float(sum(r["sums"][j] for r in res))
                records = [x for x in records if not (x["k"] == k and x["h"] == a.h)]
                records.append({"T": a.T, "k": k, "theta_h": thetas[j], "h": a.h, "s": s, "expval": val,
                                "n_strings": n_strings, "n_supports": len(groups),
                                "max_width": max(r["width"] for r in res),
                                "runtime_core_s": sum(r["search_s"] + r["contract_s"] for r in res) / len(angle_idx)})
                print(f"  k={k} <Z_{a.qubit}> = {val:.12f}", flush=True)
            out_path.write_text(json.dumps(sorted(records, key=lambda x: (x["h"], x["k"])), indent=1))
