"""Belief-propagation tensor-network state for <Z_q> on the heavy-hex circuit.

The state is a tensor network with one tensor per qubit and one bond per
heavy-hex edge, kept in the Vidal form (site tensors plus a weight vector on
every bond). RX gates act on single tensors. Each RZZ gate doubles the bond
it acts on; the bond is then truncated to at most `chi` values by a simple
update, in which the weights on the neighbouring bonds stand in for the rest
of the network. Expectation values are evaluated with belief propagation on
the norm network: one positive matrix per directed edge is iterated to a
fixed point and used as the environment of the measured site.

This implementation uses simple update with BP readout. Tindall et al.
(PRX Quantum 5, 010308) also regauge the state with BP after every Trotter
step. Here the BP messages never feed back into the evolution. Both bond
truncation and the tree approximation used at readout can introduce error.

With --lightcone only the gates in the backward light cone of the measured
qubit are applied, which changes nothing in the exact value and keeps the
bonds far from that qubit small; one evolution is then needed per depth.
With --chis 0 no bond is truncated, so the only error left is that of the
environment. Bonds then reach 2**(T-1) next to the measured qubit, and
T = 10 needs about 15 GB.

Usage: python bp_tn.py [--chis 16,32,64] [--tmax 10] [--workers 8]
       python bp_tn.py --lightcone --chis 0 --tmin 5 --tmax 10 [--qubit 62]
Writes results/bp_tn_q{qubit}.json (one record per angle, depth and chi);
light-cone runs go to results/bp_tn_cone_q{qubit}.json, with chi = 0 for
untruncated bonds.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from circuit import THETA_J
from topology import heavy_hex_edges

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "bp_tn_q62.json"
N = 127
QUBIT = 62
Z = np.diag([1.0, -1.0])


class State:
    """Site tensors gam[q] with axes (physical, bond to nbrs[q][0], ...) and
    bond weights lam[frozenset((a, b))]."""

    def __init__(self, edges):
        self.edges = [tuple(e) for e in edges]
        self.nbrs = {q: [] for q in range(N)}
        for a, b in self.edges:
            self.nbrs[a].append(b)
            self.nbrs[b].append(a)
        self.gam = {}
        for q in range(N):
            t = np.zeros((2,) + (1,) * len(self.nbrs[q]), dtype=complex)
            t[(0,) + (0,) * len(self.nbrs[q])] = 1.0
            self.gam[q] = t
        self.lam = {frozenset(e): np.ones(1) for e in self.edges}
        self.plain = False  # True: bonds are never truncated and carry no weights
        self.discarded = 0.0  # largest weight discarded in any one truncation

    def axis(self, q, nb):
        return 1 + self.nbrs[q].index(nb)

    def scale(self, q, skip=None, power=1.0):
        """gam[q] with the bond weights (to the given power) multiplied in,
        except on the bond to `skip`."""
        t = self.gam[q]
        if self.plain:
            return t
        for nb in self.nbrs[q]:
            if nb == skip:
                continue
            w = self.lam[frozenset((q, nb))] ** power
            shape = [1] * t.ndim
            shape[self.axis(q, nb)] = -1
            t = t * w.reshape(shape)
        return t

    def rx(self, theta, sites=None):
        c, s = math.cos(theta / 2), math.sin(theta / 2)
        u = np.array([[c, -1j * s], [-1j * s, c]])
        for q in range(N) if sites is None else sites:
            self.gam[q] = np.tensordot(u, self.gam[q], axes=(1, 0))

    def rzz_plain(self, a, b, theta):
        """The same gate with the bond doubled and nothing else done."""
        key = frozenset((a, b))
        for q, other, coeffs in ((a, b, (math.cos(theta / 2), -1j * math.sin(theta / 2))), (b, a, (1.0, 1.0))):
            t = self.gam[q]
            zt = t * np.array([1.0, -1.0]).reshape((2,) + (1,) * (t.ndim - 1))
            self.gam[q] = np.concatenate([coeffs[0] * t, coeffs[1] * zt], axis=self.axis(q, other))
        self.lam[key] = np.ones(2 * len(self.lam[key]))

    def rzz(self, a, b, theta, chi):
        """exp(-i theta/2 Z_a Z_b) = cos(theta/2) - i sin(theta/2) Z_a Z_b."""
        key = frozenset((a, b))
        lam = self.lam[key]
        k = len(lam)
        parts = {}
        for q, other, coeffs in ((a, b, (math.cos(theta / 2), -1j * math.sin(theta / 2))), (b, a, (1.0, 1.0))):
            t = np.moveaxis(self.scale(q, skip=other), self.axis(q, other), -1)
            zt = t * np.array([1.0, -1.0]).reshape((2,) + (1,) * (t.ndim - 1))
            grown = np.concatenate([coeffs[0] * t, coeffs[1] * zt], axis=-1)  # bond 2k
            qmat, r = np.linalg.qr(grown.reshape(-1, 2 * k))
            parts[q] = (qmat, r, grown.shape[:-1])
        lam2 = np.concatenate([lam, lam])
        u, s, vh = np.linalg.svd((parts[a][1] * lam2) @ parts[b][1].T, full_matrices=False)
        keep = min(chi, int(np.sum(s > 1e-14 * s[0])))
        self.discarded = max(self.discarded, float(np.sum(s[keep:] ** 2) / np.sum(s**2)))
        s = s[:keep] / np.linalg.norm(s[:keep])
        self.lam[key] = s
        for q, other, m in ((a, b, u[:, :keep]), (b, a, vh[:keep].T)):
            qmat, _, shape = parts[q]
            t = (qmat @ m).reshape(shape + (keep,))
            self.gam[q] = np.moveaxis(t, -1, self.axis(q, other))
            # Divide the neighbouring weights back out.
            for nb in self.nbrs[q]:
                if nb == other:
                    continue
                w = self.lam[frozenset((q, nb))]
                shape_w = [1] * self.gam[q].ndim
                shape_w[self.axis(q, nb)] = -1
                self.gam[q] = self.gam[q] / w.reshape(shape_w)

    def step(self, theta_h, chi):
        for a, b in self.edges:
            self.rzz(a, b, THETA_J, chi)
        self.rx(theta_h)

    def expect_z(self, q0, tol=1e-10, max_iter=500, *, reverse_messages=False):
        """Single Z or nearest-neighbour ZZ with the BP environment."""
        site = {q: self.scale(q, power=0.5) for q in range(N)}
        msg = {}
        for a, b in self.edges:
            d = len(self.lam[frozenset((a, b))])
            msg[(a, b)] = np.eye(d, dtype=complex) / d
            msg[(b, a)] = np.eye(d, dtype=complex) / d

        def absorb(q, skip):
            """Contract the incoming messages into site[q] (ket side), except from `skip`."""
            t = site[q]
            for nb in self.nbrs[q]:
                if nb == skip:
                    continue
                ax = self.axis(q, nb)
                t = np.moveaxis(np.tensordot(t, msg[(nb, q)], axes=(ax, 0)), -1, ax)
            return t

        order = list(msg)
        if reverse_messages:
            order.reverse()
        for it in range(1, max_iter + 1):
            diff = 0.0
            for (a, b) in order:
                ax = self.axis(a, b)
                ket = np.moveaxis(absorb(a, b), ax, -1)
                bra = np.moveaxis(site[a].conj(), ax, -1)
                d = ket.shape[-1]
                new = ket.reshape(-1, d).T @ bra.reshape(-1, d)
                new = (new + new.conj().T) / 2
                new /= np.trace(new).real
                diff = max(diff, float(np.abs(new - msg[(a, b)]).max()))
                msg[(a, b)] = new
            if diff < tol:
                break
        else:
            raise RuntimeError(f"BP did not converge in {max_iter} iterations")
        if isinstance(q0, tuple):
            a, b = q0
            if b not in self.nbrs[a]:
                raise ValueError("Pair measurement requires neighbouring sites")

            def blocks(q, other):
                # Leave both indices of the shared bond open. Each end
                # already carries sqrt(lambda) on the ket and the bra.
                ax = self.axis(q, other)
                ket = np.moveaxis(absorb(q, other), ax, -1)
                bra = np.moveaxis(site[q].conj(), ax, -1)
                d = ket.shape[-1]
                return [x.reshape(-1, d).T @ y.reshape(-1, d) for x, y in zip(ket, bra)]

            a0, a1 = blocks(a, b)
            b0, b1 = blocks(b, a)
            norm = np.sum((a0 + a1) * (b0 + b1))
            return float((np.sum((a0 - a1) * (b0 - b1)) / norm).real), it
        ket = absorb(q0, None)
        bra = site[q0].conj()
        rho = ket.reshape(2, -1) @ bra.reshape(2, -1).T
        return float((np.trace(Z @ rho) / np.trace(rho)).real), it


def run_cone(args, *, gate_order="forward", reverse_messages=False, edges=None):
    """One depth, gates restricted to the backward light cone of `qubit`;
    chi = 0 leaves every bond untruncated."""
    k, chi, T, qubit = args
    theta = k * math.pi / 32
    state = State(heavy_hex_edges(N) if edges is None else edges)
    if gate_order not in ("forward", "reverse", "alternating"):
        raise ValueError(gate_order)
    state.plain = chi == 0
    active = [set() for _ in range(T + 1)]
    active[T] = set(qubit) if isinstance(qubit, tuple) else {qubit}
    for t in range(T, 0, -1):
        active[t - 1] = set(active[t]).union(*[state.nbrs[q] for q in active[t]])
    t0 = time.process_time()
    for t in range(1, T + 1):
        if t > 1:  # the first RZZ layer acts on |0...0> and is a global phase
            # Keep tensor axes and the BP update schedule fixed.
            reverse = gate_order == "reverse" or (gate_order == "alternating" and t % 2 == 1)
            for a, b in (reversed(state.edges) if reverse else state.edges):
                if a in active[t] or b in active[t]:
                    if state.plain:
                        state.rzz_plain(a, b, THETA_J)
                    else:
                        state.rzz(a, b, THETA_J, chi)
        state.rx(theta, sorted(active[t]))
    val, iters = state.expect_z(qubit, reverse_messages=reverse_messages)
    return [{"T": T, "k": k, "theta_h": theta, "chi": chi, "qubit": qubit, "expval": val, "bp_iterations": iters,
             "max_bond": max(len(v) for v in state.lam.values()),
             "max_discarded_weight": state.discarded, "cpu_s": time.process_time() - t0}]


def run(args):
    k, chi, t_max, t_min = args
    theta = k * math.pi / 32
    state = State(heavy_hex_edges(N))
    out = []
    t0 = time.process_time()
    for T in range(1, t_max + 1):
        state.step(theta, chi)
        if T >= t_min:
            val, iters = state.expect_z(QUBIT)
            out.append({"T": T, "k": k, "theta_h": theta, "chi": chi, "expval": val, "bp_iterations": iters,
                        "max_bond": max(len(v) for v in state.lam.values()),
                        "max_discarded_weight": state.discarded, "cpu_s": time.process_time() - t0})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chis", default="16,32,64")
    ap.add_argument("--angles", default=",".join(str(k) for k in range(17)))
    ap.add_argument("--tmax", type=int, default=10)
    ap.add_argument("--tmin", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lightcone", action="store_true")
    ap.add_argument("--qubit", type=int, default=QUBIT)
    ap.add_argument("--tag", default="", help="suffix for the output file, to keep concurrent runs apart")
    a = ap.parse_args()
    chis = [int(c) for c in a.chis.split(",")]
    if a.lightcone:
        OUT = RESULTS / f"bp_tn_cone_q{a.qubit}{a.tag}.json"
        jobs = [(int(k), chi, T, a.qubit) for chi in chis for T in range(a.tmin, a.tmax + 1) for k in a.angles.split(",")]
        fn = run_cone
    else:
        assert a.qubit == QUBIT, "full-network runs measure qubit 62; use --lightcone for others"
        jobs = [(int(k), chi, a.tmax, a.tmin) for chi in chis for k in a.angles.split(",")]
        fn = run
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fn, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            new = f.result()
            fresh = {(r["T"], r["k"], r["chi"]) for r in new}
            records = json.loads(OUT.read_text()) if OUT.exists() else []
            records = [r for r in records if (r["T"], r["k"], r["chi"]) not in fresh] + new
            OUT.write_text(json.dumps(sorted(records, key=lambda r: (r["chi"], r["k"], r["T"])), indent=1))
            print(f"{n}/{len(jobs)} chi={new[0]['chi']} T={new[-1]['T']} k={new[0]['k']} cpu {new[-1]['cpu_s']:.0f}s", flush=True)
