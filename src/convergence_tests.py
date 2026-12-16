"""What would a convergence test have reported where the exact answer is known?

For every pair of neighbouring resource settings of one method (a lower and a
higher Pauli cap, threshold or bond dimension) and every depth with exact
values, a convergence test accepts the higher setting when the two runs differ
by at most EPS at all 17 angles. This script counts how often that verdict
agrees with the exact error of the higher setting.

It also applies the lost-norm screen, 1 - norm_sq <= 0.01, chosen on qubit 62,
to the capped Pauli runs on qubits 53 and 26, where it was not fitted.

Usage: python src/convergence_tests.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import exact_dataset
from qubit_study import load_exact

RESULTS = Path(__file__).resolve().parents[1] / "results"
EPS = 0.02
SCREEN = 0.01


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
        return {(r["T"], r["k"]): r["expval"] for r in exact_dataset.build()}
    pauli = {(r["k"], r["budget_terms"], T): v for r in read(f"pauli_prop_caps_q{q}.json") for T, v in enumerate(r["expval"])}
    return {(T, k): v for T, d in load_exact(q, pauli).items() for k, v in d.items()}


def worst(a, b, T):
    ks = [k for k in range(1, 16) if (T, k) in a and (T, k) in b]
    return max(abs(a[T, k] - b[T, k]) for k in ks) if len(ks) == 15 else None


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
