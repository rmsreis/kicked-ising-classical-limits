"""
Compare every approximate tier with the exact split-picture reference.

Reads results/hybrid_exact_T{T}_q62.json (written by hybrid_exact.py), takes
T = 9 and T = 10 from results/exact_reference_q62.csv (computed by
tn_exact.py), and prints, for each depth with a complete 17-angle exact reference:

- the spread between different Heisenberg/Schroedinger splits (the internal
  check of the reference),
- the maximum error of every sparse-Pauli cap and every MPS tier,
- the exact-referenced validated depth T_val of every Pauli cap.

For T <= 4 the Pauli expansion at B = 10^6 is untruncated (at most 2774
terms), so that tier is used as the reference there.

Usage: python src/exact_comparison.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import exact_dataset

RESULTS = Path(__file__).resolve().parents[1] / "results"
PP_FILES = ["pauli_prop_q62.json", "pauli_prop_budgets_q62.json", "pauli_prop_budgets2_q62.json"]
TOL = 0.02
N_ANGLES = 17
REF_B = 1_000_000
external: dict = {}  # {T: max |hybrid_exact value - tn_exact value|} at the angles where both exist


def load_pauli() -> dict:
    ev = {}
    for f in PP_FILES:
        for r in json.loads((RESULTS / f).read_text()):
            for T, e in enumerate(r["expval"]):
                ev[(round(r["theta_h"], 4), r["budget_terms"], T)] = e
    return ev


def load_mps() -> dict:
    out = {}
    for r in json.loads((RESULTS / "mps_fine_q62.json").read_text()):
        for T, e in zip(r["t_values"], r["expval"]):
            if e is not None:
                out[(round(r["theta_h"], 4), f"chi={r['chi']} (Aer)", T)] = e
    for r in json.loads((RESULTS / "mps_chi128_bluequbit_q62.json").read_text()):
        if r.get("expval") is not None:
            out[(round(r["theta_h"], 4), "chi=128 (BlueQubit)", r["T"])] = r["expval"]
    return out


def load_exact() -> tuple[dict, dict]:
    """Return ({T: {theta: value}}, {T: max spread between splits})."""
    exact, spread = {}, {}
    for path in sorted(RESULTS.glob("hybrid_exact_T*_q62.json")):
        by_theta: dict = {}
        for r in json.loads(path.read_text()):
            by_theta.setdefault(round(r["theta_h"], 4), {})[r["h"]] = r["expval"]
        if not by_theta:
            continue
        T = int(path.name.split("_T")[1].split("_")[0])
        # Prefer the split with the most Heisenberg steps, which has the smallest MPS.
        exact[T] = {th: v[max(v)] for th, v in by_theta.items()}
        spread[T] = max((max(v.values()) - min(v.values()) for v in by_theta.values() if len(v) > 1), default=None)
    # Depths whose hybrid_exact grid is incomplete or absent (T = 9, 10) come from
    # the released dataset, which takes them from tn_exact.py.
    for T, values in exact_dataset.load().items():
        if len(exact.get(T, {})) < N_ANGLES:
            own = exact.get(T, {})
            exact[T] = {round(k * math.pi / 32, 4): v for k, v in enumerate(values)}
            if own:
                external[T] = max(abs(own[th] - exact[T][th]) for th in own)
    return exact, spread


def max_error(est: dict, ref: dict) -> tuple[float, float, int]:
    errs = {th: abs(est[th] - ref[th]) for th in ref if th in est}
    worst = max(errs, key=errs.get)
    return errs[worst], worst, len(errs)


if __name__ == "__main__":
    pauli, mps = load_pauli(), load_mps()
    exact, spread = load_exact()
    caps = sorted({b for (_, b, _) in pauli})
    tiers = sorted({c for (_, c, _) in mps})
    angles = sorted({th for (th, b, _) in pauli if b == REF_B})
    for T in range(1, 5):
        exact.setdefault(T, {th: pauli[(th, REF_B, T)] for th in angles})
    full = [T for T in sorted(exact) if len(exact[T]) == N_ANGLES]

    for T in sorted(exact):
        s = spread.get(T)
        note = "" if s is None else f", max spread between splits {s:.1e}"
        if T in external:
            note += f", tensor-network split, max difference from hybrid_exact.py at its angles {external[T]:.1e}"
        if T == 9:
            pub = exact_dataset.published_T9()
            diff = max(abs(exact[T][round(k * math.pi / 32, 4)] - v) for k, v in enumerate(pub))
            note += f", max difference from the published values {diff:.1e}"
        print(f"T={T}: exact reference at {len(exact[T])} angles{note}")
    print()

    print("Maximum |estimate - exact| over the grid (angle of the maximum)")
    print("tier".ljust(22) + "".join(f"T={T}".ljust(18) for T in full if T >= 5))
    for b in caps:
        cells = []
        for T in (T for T in full if T >= 5):
            est = {a: pauli[(a, b, T)] for a in angles if (a, b, T) in pauli}
            if not est:
                cells.append("-".ljust(18))
                continue
            e, th, _ = max_error(est, exact[T])
            cells.append(f"{e:.4f} ({th:.3f}){'*' if e > TOL else ' '}".ljust(18))
        print(f"Pauli B={b:<14}" + "".join(cells))
    for c in tiers:
        cells = []
        for T in (T for T in full if T >= 5):
            est = {a: mps[(a, c, T)] for a in angles if (a, c, T) in mps}
            e, th, n = max_error(est, exact[T])
            cells.append(f"{e:.4f} ({th:.3f}) n={n}".ljust(18))
        print(f"MPS {c:<18}" + "".join(cells))
    print("* exceeds the tolerance", TOL)
    print()

    print(f"Exact-referenced validated depth (deepest exact depth available: T={full[-1]})")
    for b in caps:
        t_val = 0
        for T in full:
            if T != t_val + 1:
                break
            if max_error({a: pauli[(a, b, T)] for a in angles}, exact[T])[0] > TOL:
                break
            t_val = T
        passes = [T for T in full if max_error({a: pauli[(a, b, T)] for a in angles}, exact[T])[0] <= TOL]
        bound = ">=" if t_val == full[-1] else "  "
        print(f"B={b:<10} T_val {bound}{t_val}   passing depths {passes}")
