"""Tests whether the T_c(B) resource-scaling curve (analysis.py) can be
explained by a measurable diagnostic already recorded during the sparse
Pauli-propagation sweep, rather than being purely a fit against the budget
B after the fact.

Two candidate mechanisms, tested in order:

1. Raw (untruncated) Pauli-term count crossing B. FALSIFIED by inspection:
   n_terms(T) is nearly theta-independent through T=4 (~2600-2800 terms)
   and explodes past 10^6 by T=5 at every interior theta tested -- if this
   were the mechanism, every budget from 5,000 to 1,000,000 would show the
   same abrupt breakdown around T=5, not the smoothly rising T_c(B) that is
   actually measured (4 at B=5e3, up to 8 at B=2e5).

2. Cumulative discarded coefficient mass (`dropped_mass`, recorded per
   (theta, budget, T) in the raw sweep JSON -- see pauli_prop.py's
   run_pauli_propagation). Hypothesis: a bigger budget doesn't just survive
   one more Trotter step before truncating -- it retains far more L1
   coefficient weight for many subsequent steps, so downstream observable
   error accumulates more slowly. If self-consistency error tracks
   dropped_mass across *all* (theta, budget, T) triples regardless of which
   specific budget produced them, that is a genuine mechanistic link
   between resource budget and reproducible depth, not a curve fit.

Reports the correlation and a log-log fit; does not force a conclusion if
the data doesn't support one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analysis import determine_T_star, resource_scaling_curve  # noqa: E402
from consolidate import build_pp_table  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def _load_raw_pp() -> list[dict]:
    rows = json.loads((RESULTS_DIR / "pauli_prop_q62.json").read_text())
    extra_path = RESULTS_DIR / "pauli_prop_budgets_q62.json"
    if extra_path.exists():
        rows += json.loads(extra_path.read_text())
    extra2_path = RESULTS_DIR / "pauli_prop_budgets2_q62.json"
    if extra2_path.exists():
        rows += json.loads(extra2_path.read_text())
    return rows


def build_dropped_mass_table(raw_rows: list[dict]) -> dict:
    """table[theta][budget][T] -> cumulative dropped_mass at that step."""
    table: dict = {}
    for r in raw_rows:
        th = round(r["theta_h"], 4)
        b = r["budget_terms"]
        table.setdefault(th, {}).setdefault(b, {})
        for T, dm in enumerate(r["dropped_mass"]):
            table[th][b][T] = dm
    return table


def build_n_terms_table(raw_rows: list[dict]) -> dict:
    table: dict = {}
    for r in raw_rows:
        th = round(r["theta_h"], 4)
        b = r["budget_terms"]
        table.setdefault(th, {}).setdefault(b, {})
        for T, n in enumerate(r["n_terms"]):
            table[th][b][T] = n
    return table


def test_raw_term_count_hypothesis(n_terms_table: dict, pp_tiers: list) -> None:
    """For each budget, find the smallest T at which the *best-available*
    (largest-budget) run's raw term count first exceeds that budget, and
    compare against the actually-measured T_c(B). If hypothesis 1 held,
    these would roughly match."""
    ref = pp_tiers[-1]
    print("Hypothesis 1 (raw term-count crossing) -- predicted vs measured T_c:")
    for b in pp_tiers[:-1]:
        predicted = None
        for th, chi_d in n_terms_table.items():
            if ref not in chi_d:
                continue
            for T in sorted(chi_d[ref]):
                if chi_d[ref][T] > b:
                    predicted = T if predicted is None else min(predicted, T)
                    break
        print(f"  B={b:>9d}  earliest-crossing T (any theta)={predicted}")


def _collect_triples(pp_table: dict, dropped_mass_table: dict, pp_tiers: list) -> list[dict]:
    """Every (theta, budget, T) triple with err (vs. best-available
    reference), dropped_mass at that budget, and dropped_mass at the
    reference tier (needed for the triangle-inequality bound below)."""
    ref = pp_tiers[-1]
    rows = []
    for th in pp_table:
        if ref not in pp_table[th]:
            continue
        for b in pp_tiers[:-1]:
            if b not in pp_table[th]:
                continue
            for T in pp_table[th][b]:
                if T not in pp_table[th][ref]:
                    continue
                err = abs(pp_table[th][b][T] - pp_table[th][ref][T])
                dm_b = dropped_mass_table.get(th, {}).get(b, {}).get(T)
                dm_ref = dropped_mass_table.get(th, {}).get(ref, {}).get(T)
                if dm_b is None or dm_ref is None:
                    continue
                rows.append({"theta": th, "budget": b, "T": T, "err": err, "dm_b": dm_b, "dm_ref": dm_ref})
    return rows


def verify_error_bound(rows: list[dict]) -> dict:
    """err(T,B) <= dropped_mass(T,B) + dropped_mass(T,ref) is a provable
    consequence of the Heisenberg-picture propagation, not a fit: dropping a
    Pauli term of coefficient c changes the T-step expectation value by at
    most |c| (since |<0|P|0>|<=1 for any Pauli string P), so the total
    perturbation from all dropped terms up to step T is bounded by the
    cumulative dropped coefficient mass; applying this to both the B-tier
    and the reference-tier trajectories and using the triangle inequality on
    their difference gives the sum of the two. Checked here against every
    collected triple -- report whether it actually holds, not assumed."""
    violations = 0
    worst_margin = float("inf")
    for row in rows:
        bound = row["dm_b"] + row["dm_ref"]
        margin = bound - row["err"]
        worst_margin = min(worst_margin, margin)
        if margin < -1e-9:
            violations += 1
    return {"n_checked": len(rows), "violations": violations, "worst_margin": worst_margin}


def fit_pooled_and_per_T(rows: list[dict]) -> dict:
    """Log-log power-law fit err ~ c * dropped_mass^p, both pooled across
    every T (weaker signal -- different T mix in a slowly-drifting
    normalization) and separately within each fixed T (much stronger
    signal, per the per-T Pearson correlations found in exploration)."""
    clean = [r for r in rows if r["dm_b"] > 0 and r["err"] > 0]
    dm = np.array([r["dm_b"] for r in clean])
    err = np.array([r["err"] for r in clean])
    log_dm, log_err = np.log(dm), np.log(err)

    pearson_pooled = float(np.corrcoef(log_dm, log_err)[0, 1])
    rank_dm = np.argsort(np.argsort(dm))
    rank_err = np.argsort(np.argsort(err))
    spearman_pooled = float(np.corrcoef(rank_dm, rank_err)[0, 1])
    p_pooled, logc_pooled = np.polyfit(log_dm, log_err, 1)
    pred = p_pooled * log_dm + logc_pooled
    r2_pooled = 1.0 - np.sum((log_err - pred) ** 2) / np.sum((log_err - log_err.mean()) ** 2)

    per_T = {}
    by_T: dict = {}
    for r in clean:
        by_T.setdefault(r["T"], []).append(r)
    for T, group in sorted(by_T.items()):
        if len(group) < 5:
            continue
        gdm = np.log([g["dm_b"] for g in group])
        gerr = np.log([g["err"] for g in group])
        r = float(np.corrcoef(gdm, gerr)[0, 1])
        slope, intercept = np.polyfit(gdm, gerr, 1)
        per_T[T] = {"n": len(group), "pearson_loglog": r, "slope": float(slope), "intercept": float(intercept)}

    return {
        "n_points": len(clean),
        "pooled": {
            "pearson_loglog": pearson_pooled,
            "spearman": spearman_pooled,
            "fit_p": float(p_pooled),
            "fit_c": float(np.exp(logc_pooled)),
            "fit_r2": float(r2_pooled),
        },
        "per_T": per_T,
        "dropped_mass": dm,
        "err": err,
        "rows": clean,
    }


if __name__ == "__main__":
    raw = _load_raw_pp()
    pp_table = build_pp_table()
    dropped_mass_table = build_dropped_mass_table(raw)
    n_terms_table = build_n_terms_table(raw)

    from analysis import available_tiers

    pp_tiers = available_tiers(pp_table)
    print(f"PP tiers: {pp_tiers}\n")

    test_raw_term_count_hypothesis(n_terms_table, pp_tiers)

    rows = _collect_triples(pp_table, dropped_mass_table, pp_tiers)

    print("\nRigorous bound: err(T,B) <= dropped_mass(T,B) + dropped_mass(T,ref)")
    bound_result = verify_error_bound(rows)
    print(f"  checked {bound_result['n_checked']} triples, {bound_result['violations']} violations")
    print(f"  worst margin (bound - err, should be >= 0): {bound_result['worst_margin']:.3e}")

    print("\nHypothesis 2 (cumulative dropped Pauli-weight mass) -- pooled across all T:")
    fit_result = fit_pooled_and_per_T(rows)
    pooled = fit_result["pooled"]
    print(f"  n points: {fit_result['n_points']}")
    print(f"  Pearson correlation (log-log): {pooled['pearson_loglog']:.3f}")
    print(f"  Spearman correlation: {pooled['spearman']:.3f}")
    print(f"  Fit: err ~ {pooled['fit_c']:.4g} * dropped_mass^{pooled['fit_p']:.3f}, R^2={pooled['fit_r2']:.3f}")

    print("\nSame relationship, fit separately within each fixed T (much stronger):")
    for T, d in fit_result["per_T"].items():
        print(f"  T={T:>2} n={d['n']:>3} pearson(loglog)={d['pearson_loglog']:.3f} slope={d['slope']:.3f} intercept={d['intercept']:.3f}")
