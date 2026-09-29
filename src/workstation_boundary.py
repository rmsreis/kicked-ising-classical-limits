"""Reproduces the cross-method discrepancy D(T) (Table tab:results) and the
per-depth dropped-mass regression (Table tab:dropped) from results/*.json.
Pure standard library, so it runs without the simulation environment."""
import json
import math
import random
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
PP_FILES = ["pauli_prop_q62.json", "pauli_prop_budgets_q62.json", "pauli_prop_budgets2_q62.json"]
WORKSTATION_B = 100_000
REF_B = 1_000_000
CLIFFORD_PI2 = 1.5708


def load_pp():
    ev, dm = {}, {}
    for f in PP_FILES:
        for r in json.loads((RESULTS / f).read_text()):
            th, b = round(r["theta_h"], 4), r["budget_terms"]
            for T, (e, d) in enumerate(zip(r["expval"], r["dropped_mass"])):
                ev[(th, b, T)] = e
                dm[(th, b, T)] = d
    return ev, dm


def load_mps_fine():
    out = {}
    for r in json.loads((RESULTS / "mps_fine_q62.json").read_text()):
        for T, e in zip(r["t_values"], r["expval"]):
            if e is not None:
                out[(round(r["theta_h"], 4), r["chi"], T)] = e
    return out


def cross_method(ev, mps, T_max=10):
    angles = sorted({th for (th, b, _) in ev if b == WORKSTATION_B})
    print("T  D(chi64 vs PP 1e5, both ran)  n  worst_theta | full-grid max (chi32 fallback, exact at pi/2)")
    for T in range(1, T_max + 1):
        both, full = {}, {}
        for th in angles:
            p = ev[(th, WORKSTATION_B, T)]
            if (th, 64, T) in mps:
                both[th] = abs(mps[(th, 64, T)] - p)
            for chi in (64, 32, 16):
                if (th, chi, T) in mps:
                    full[th] = abs(mps[(th, chi, T)] - p)
                    break
            else:
                if th == CLIFFORD_PI2:
                    full[th] = abs(p - ev[(th, REF_B, T)])
        w = max(both, key=both.get)
        print(f"{T:<2} {both[w]:.4f}  {len(both)}  {w} | {max(full.values()):.4f} over {len(full)} angles")


def _ols(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    p = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
    return p, my - p * mx


def _pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))


def _ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def dropped_mass_regression(ev, dm, n_boot=1000, seed=0):
    rows = [
        (T, abs(e - ev[(th, REF_B, T)]), dm[(th, b, T)], dm[(th, REF_B, T)])
        for (th, b, T), e in ev.items()
        if b != REF_B and T >= 1 and (th, REF_B, T) in ev
    ]
    print(f"triples: {len(rows)}; err > dm_b: {sum(err > d + 1e-9 for _, err, d, _ in rows)}; "
          f"err > dm_b + dm_ref: {sum(err > d + dr + 1e-9 for _, err, d, dr in rows)}")
    rng = random.Random(seed)
    by_T = {}
    for T, err, d, _ in rows:
        if err > 0 and d > 0:
            by_T.setdefault(T, []).append((math.log10(d), math.log10(err)))
    print("T  n  pearson spearman p_T [95% CI]  |res|_50 |res|_95 (decades)")
    for T, g in sorted(by_T.items()):
        if len(g) < 5:
            continue
        x, y = [a for a, _ in g], [b for _, b in g]
        p, c = _ols(x, y)
        res = sorted(abs(yy - (p * xx + c)) for xx, yy in g)
        boot = []
        for _ in range(n_boot):
            idx = [rng.randrange(len(g)) for _ in g]
            xs = [x[i] for i in idx]
            if len(set(xs)) > 1:
                boot.append(_ols(xs, [y[i] for i in idx])[0])
        boot.sort()
        lo, hi = boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot)) - 1]
        print(f"{T:<2} {len(g):<4} {_pearson(x, y):.2f} {_pearson(_ranks(x), _ranks(y)):.2f} "
              f"{p:.2f} [{lo:.2f},{hi:.2f}] {res[len(res) // 2]:.2f} {res[int(0.95 * (len(res) - 1))]:.2f}")


def vs_converged_reference(ev, mps, T=5):
    path = RESULTS / f"local_mps_T{T}_convergence_q62.json"
    if not path.exists():
        return
    rows = json.loads(path.read_text())
    chis = sorted({r["chi"] for r in rows})
    ref = {round(r["theta_h"], 4): r["expval"] for r in rows if r["chi"] == chis[-1]}
    spread = max(abs(r["expval"] - ref[round(r["theta_h"], 4)]) for r in rows)
    print(f"T={T}: max spread across chi={chis}: {spread:.1e} over {len(ref)} angles")
    for label, est in [
        ("PP B=1e5", {th: ev[(th, WORKSTATION_B, T)] for th in ref}),
        ("PP B=1e6", {th: ev[(th, REF_B, T)] for th in ref}),
        ("MPS chi=64", {th: mps[(th, 64, T)] for th in ref if (th, 64, T) in mps}),
    ]:
        print(f"  max |{label} - converged| = {max(abs(v - ref[th]) for th, v in est.items()):.4f} over {len(est)} angles")


if __name__ == "__main__":
    ev, dm = load_pp()
    mps = load_mps_fine()
    cross_method(ev, mps)
    print()
    vs_converged_reference(ev, mps)
    print()
    dropped_mass_regression(ev, dm)
