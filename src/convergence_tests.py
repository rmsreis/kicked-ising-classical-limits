"""What would a convergence test have reported where the exact answer is known?

For every pair of neighbouring resource settings of one method (a lower and a
higher Pauli cap, threshold or bond dimension) and every depth with exact
values, a convergence test accepts the higher setting when the two runs differ
by at most EPS at all 15 interior angles. This script counts how often that verdict
agrees with the exact error of the higher setting.

It also applies the lost-norm screen, 1 - norm_sq <= 0.01, chosen on qubit 62,
to the capped Pauli runs on qubits 53 and 26, where it was not fitted, and
compares the two rules on equal terms: per angle and per whole grid, on the
same larger runs, with the share of those runs that is wrong anyway, with both
rules accepting the same number of results, at three tolerances, and with
three runs instead of two.

Usage: python src/convergence_tests.py
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np

import exact_dataset
from qubit_study import load_exact

RESULTS = Path(__file__).resolve().parents[1] / "results"
EPS = 0.02
SCREEN = 0.01
ACTIVE = 1e-9  # truncation counts as active when the lost norm exceeds this
RATIOS = ((1, 2), (2, 5), (5, 10), (10, 50), (50, 501))


def read(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else []


def index(r):
    return r["k"] if "k" in r else round(r["theta_h"] * 32 / math.pi)


def runs(q: int) -> dict:
    """{family: {setting: {(T, k): value}}}, settings ordered from low to high resource."""
    fam: dict = {"cap": {}, "threshold": {}, "network, full": {}, "network, light cone": {}}
    caps = (read("pauli_prop_budgets_q62.json") + read("pauli_prop_budgets2_q62.json") + read("pauli_prop_q62.json")
            if q == 62 else read(f"pauli_prop_caps_q{q}.json"))
    for r in caps:
        for T, v in enumerate(r["expval"]):
            fam["cap"].setdefault(r["budget_terms"], {})[T, index(r)] = v
    for r in read(f"spd_external_q{q}.json"):
        fam["threshold"].setdefault(1 / r["threshold"], {})[r["T"], r["k"]] = r["expval"]
    if q == 62:
        for r in read("bp_tn_q62.json"):
            fam["network, full"].setdefault(r["chi"], {})[r["T"], r["k"]] = r["expval"]
    for name in (f"bp_tn_cone_q{q}.json", f"bp_tn_cone_q{q}_trunc.json"):
        for r in read(name):
            if r["chi"]:
                fam["network, light cone"].setdefault(r["chi"], {})[r["T"], r["k"]] = r["expval"]
    return fam


def exact(q: int) -> dict:
    if q == 62:
        return {(t, k): v for t, values in exact_dataset.load().items() for k, v in enumerate(values)}
    pauli = {(r["k"], r["budget_terms"], T): v for r in read(f"pauli_prop_caps_q{q}.json") for T, v in enumerate(r["expval"])}
    return {(T, k): v for T, d in load_exact(q, pauli).items() for k, v in d.items()}


def worst(a, b, T):
    ks = [k for k in range(1, 16) if (T, k) in a and (T, k) in b]
    return max(abs(a[T, k] - b[T, k]) for k in ks) if len(ks) == 15 else None


def capped(q: int):
    """(caps, depths, f) with f(cap, T) = values, lost norm and error at the 15 interior angles."""
    ex, g = exact(q), {}
    depths = range(5, 11 if q == 62 else 10)
    for r in read("pauli_norm_T10_q62.json" if q == 62 else f"pauli_prop_caps_q{q}.json"):
        if 1 <= index(r) <= 15:
            for T in depths:
                g[r["budget_terms"], T, index(r)] = (
                    r["expval"][T], 1 - r["norm_sq"][T], abs(r["expval"][T] - ex[T, index(r)]))
    return sorted({b for b, _, _ in g}), depths, lambda b, T: np.array([g[b, T, k] for k in range(1, 16)]).T


def count(accept, bad) -> str:
    return f"{int(np.sum(accept))} accepted, {int(np.sum(accept & bad))} wrongly"


def lowest(score, m):
    """Accept the m results with the smallest score."""
    keep = np.zeros(len(score), bool)
    keep[np.argsort(score, kind="stable")[:m]] = True
    return keep


def equal_terms(q: int, eps: float) -> None:
    caps, depths, f = capped(q)
    print(f"\nZ_{q}, tolerance {eps}: both rules on the same larger runs")
    for lo, hi in RATIOS:
        angle, grid = [], []
        for T in depths:
            for a, b in itertools.combinations(caps, 2):
                if lo <= b / a < hi:
                    v, lost, err = f(b, T)
                    gap = abs(v - f(a, T)[0])
                    grid.append((gap.max(), lost.max(), err.max() > eps))
                    angle += [r for r in zip(gap, lost, err > eps) if r[1] > ACTIVE]
        for name, rows in (("grids ", grid), ("angles", angle)):
            if not rows:
                continue
            gap, lost, bad = np.array(rows, float).T
            bad = bad > 0
            agree, screen = gap <= eps, lost <= SCREEN
            print(f"  ratio {lo}-{hi} {name}: {len(bad)} tests, {bad.sum()} outside anyway | agreement {count(agree, bad)}"
                  f" | lost norm {count(screen, bad)}"
                  f" | lost norm, as many as agreement: {count(lowest(lost, agree.sum()), bad)}"
                  f" | agreement, as many as lost norm: {count(lowest(gap, screen.sum()), bad)}")
    rows = np.hstack([f(b, T) for b in caps for T in depths])
    rows = rows[:, rows[1] > ACTIVE]
    print(f"  distinct results, angles: {rows.shape[1]}, {(rows[2] > eps).sum()} outside | "
          f"lost norm {count(rows[1] <= SCREEN, rows[2] > eps)}")
    worst_of = np.array([f(b, T)[1:].max(axis=1) for b in caps for T in depths]).T
    print(f"  distinct results, grids: {worst_of.shape[1]}, {(worst_of[1] > eps).sum()} outside | "
          f"lost norm {count(worst_of[0] <= SCREEN, worst_of[1] > eps)}")


def three_runs(eps: float) -> None:
    caps, depths, f = capped(62)
    print(f"\nZ_62, tolerance {eps}: three runs that all agree, against the outer two alone")
    for lo, hi in ((1, 2), (2, 5), (5, 10), (10, 501)):
        grid, angle = [], []
        for T in depths:
            for a, b, c in itertools.combinations(caps, 3):
                if lo <= b / a < hi and lo <= c / b < hi:
                    va, vb, (vc, lost, err) = f(a, T)[0], f(b, T)[0], f(c, T)
                    outer = abs(va - vc) <= eps
                    every = outer & (abs(va - vb) <= eps) & (abs(vb - vc) <= eps)
                    grid.append((every.all(), outer.all(), err.max() > eps))
                    angle += [r for r in zip(every, outer, err > eps, lost) if r[3] > ACTIVE]
        for name, rows in (("grids ", grid), ("angles", angle)):
            every, outer, bad = (np.array(x, bool) for x in list(zip(*rows))[:3])
            print(f"  step ratio {lo}-{hi} {name}: {len(bad)} tests, {bad.sum()} outside anyway | "
                  f"three runs {count(every, bad)} | outer two {count(outer, bad)}")


if __name__ == "__main__":
    for q in (62, 53, 26):
        ex = exact(q)
        for family, settings in runs(q).items():
            tab = {"right accept": 0, "wrong accept": 0, "right reject": 0, "wrong reject": 0}
            wrong = []
            order = sorted(settings)
            for lo, hi in zip(order, order[1:]):
                for T in range(5, 11):
                    gap, err = worst(settings[lo], settings[hi], T), worst(settings[hi], ex, T)
                    if gap is None or err is None:
                        continue
                    verdict = "accept" if gap <= EPS else "reject"
                    right = (gap <= EPS) == (err <= EPS)
                    tab[f"{'right' if right else 'wrong'} {verdict}"] += 1
                    if not right and verdict == "accept":
                        wrong.append(f"{lo:g}->{hi:g} T={T} gap {gap:.4f} err {err:.4f}")
            if sum(tab.values()):
                print(f"Z_{q} {family:<20}", tab)
                for w in wrong:
                    print("      ", w)
    print("\nZ_62 caps, all pairs, by resource ratio: accepted / of those, outside tolerance")
    ex, settings = exact(62), runs(62)["cap"]
    for lo_r, hi_r in ((1, 2), (2, 5), (5, 10), (10, 50), (50, 501)):
        acc = bad = n = 0
        for a in settings:
            for b in settings:
                if not lo_r <= b / a < hi_r or a == b:
                    continue
                for T in range(5, 11):
                    n += 1
                    if worst(settings[a], settings[b], T) <= EPS:
                        acc += 1
                        bad += worst(settings[b], ex, T) > EPS
        print(f"  ratio {lo_r}-{hi_r}: {n} tests, {acc} accepted, {bad} wrongly")
    print(f"\nlost-norm screen 1 - norm_sq <= {SCREEN} on qubits it was not fitted to")
    for q in (53, 26):
        ex, pts = exact(q), []
        for r in read(f"pauli_prop_caps_q{q}.json"):
            for T in range(5, 10):
                if "norm_sq" in r and 1 - r["norm_sq"][T] > 1e-9:
                    pts.append((1 - r["norm_sq"][T], abs(r["expval"][T] - ex[T, r["k"]]), r["budget_terms"], T, r["k"]))
        if not pts:
            continue
        acc, bad = [p for p in pts if p[0] <= SCREEN], [p for p in pts if p[1] > EPS]
        print(f"Z_{q}: {len(pts)} points, {len(bad)} outside tolerance, smallest loss among them "
              f"{min(bad)[0] if bad else float('nan'):.4f}; screen accepts {len(acc)}, "
              f"{sum(p[1] > EPS for p in acc)} of them outside, largest accepted error {max((p[1] for p in acc), default=0):.4f}")
    for eps in (EPS, 0.01, 0.05):
        equal_terms(62, eps)
    for q in (53, 26):
        equal_terms(q, EPS)
    three_runs(EPS)
