"""Generate the nearest-neighbour and gate-order experiments.

Run each of 'pair', 'order' and 'exact' with single-threaded BLAS.
Only 'exact' needs cotengra. Completed points are reused unless --fresh.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path

from bp_tn import run_cone
from pauli_prop import TruncationBudget, run_pauli_propagation
from topology import heavy_hex_edges

RESULTS = Path(__file__).resolve().parents[1] / "results"
PAIR = (62, 63)
DEPTHS = range(5, 9)
CAPS = (2000, 10000, 50000, 100000)
ORDERS = ("forward", "reverse", "alternating", "reverse_messages")


@lru_cache(None)
def edges():
    return heavy_hex_edges()


def jobs(mode):
    if mode == "order":
        for t in range(7, 11):
            for k in (10, 14, 15):
                for chi in (32, 64):
                    for order in ORDERS:
                        yield order, chi, t, k
    elif mode == "pair":
        for cap in CAPS:
            for k in range(17):
                yield "cap", cap, max(DEPTHS), k
        for t in DEPTHS:
            for chi in (32, 64):
                for k in range(17):
                    yield "bp", chi, t, k
    elif mode == "exact":
        for t in DEPTHS:
            yield "exact", 0, t, None
    else:
        raise ValueError(mode)


def direct_zz(t, angles, sites=PAIR, graph=None):
    """Contract the whole double layer with both Z insertions, no Pauli split."""
    import cotengra as ctg
    from tn_exact import PAULI, gate_arrays, network_structure

    graph = edges() if graph is None else graph
    nbrs = defaultdict(set)
    for a, b in graph:
        nbrs[a].add(b)
        nbrs[b].add(a)
    inputs, kinds = network_structure(sites, t, graph, nbrs)
    opt = (
        "greedy"
        if t <= 6
        else ctg.HyperOptimizer(
            methods=["kahypar", "greedy"],
            max_repeats=64 if t >= 8 else 8,
            minimize="flops",
            parallel=False,
            progbar=False,
        )
    )
    tree = ctg.array_contract_tree(
        inputs, (), size_dict={i: 2 for term in inputs for i in term}, optimize=opt
    )
    if tree.contraction_width() > 24:
        tree.slice_and_reconfigure_(target_size=2**24)
    values = []
    for k in angles:
        gates = gate_arrays(k * math.pi / 32)
        arrays = [PAULI[3] if kind[0] == "p" else gates[kind] for kind in kinds]
        z = complex(tree.contract(arrays))
        if not (abs(z.imag) < 1e-9 and abs(z.real) <= 1 + 1e-9):
            raise ArithmeticError((t, k, z))
        values.append(z.real)
    return values


def measure(job):
    method, setting, t, k = job
    if method == "exact":
        return {"sites": PAIR, "expval": direct_zz(t, range(17))}
    if method == "cap":
        pp = run_pauli_propagation(edges(), k * math.pi / 32, t, PAIR, TruncationBudget(setting))
        return {"sites": PAIR, **{name: pp[name].tolist() for name in ("expval", "norm_sq")}}
    sites = PAIR if method == "bp" else 62
    order = method if method in ("reverse", "alternating") else "forward"
    (row,) = run_cone(
        (k, setting, t, sites), edges=edges(), gate_order=order, reverse_messages=method == "reverse_messages"
    )
    return {name: v for name, v in row.items() if name != "cpu_s"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pair", "order", "exact"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    path = RESULTS / f"extension_{args.mode}.json"
    rows = (
        {}
        if args.fresh or not path.exists()
        else {tuple(row["job"]): row for row in json.loads(path.read_text())}
    )
    plan = list(jobs(args.mode))
    todo = [job for job in plan if job not in rows]
    with ProcessPoolExecutor(1 if args.mode == "exact" else args.workers) as pool:
        for job, result in zip(todo, pool.map(measure, todo)):
            rows[job] = {"job": job, **result}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps([rows[j] for j in plan if j in rows], allow_nan=False, indent=1) + "\n")
            tmp.replace(path)
            print(f"{len(rows)}/{len(plan)} {job}", flush=True)


if __name__ == "__main__":
    main()
