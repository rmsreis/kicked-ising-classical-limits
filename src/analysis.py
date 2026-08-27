"""Turns the consolidated sweep tables into the T* determination and report
figures.

Error/reference strategy (see report for full justification): sparse Pauli
propagation and MPS have very different resource profiles for this circuit.
MPS convergence in bond dimension chi is used as the primary criterion:
the "modest" answer is chi=64, and its self-consistency error is
|expval(chi=64) - expval(chi=32)| -- the gap between the two finest
resolutions actually run. This is checked against three independent
cross-checks: (1) exact light-cone statevector simulation at small T,
(2) exact stabilizer simulation at the two Clifford theta_h points
(0 and pi/2), and (3) chi=128/256 spot checks at theta_h=pi/4, which
confirm chi=64 itself is *not* fully converged in the hardest region --
so this is a conservative, not optimistic, self-consistency criterion.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from consolidate import build_mps_table, build_pp_table  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
ERROR_TOLERANCE = 0.02


def worst_case_error_per_T(mps_table: dict, chi_modest: int = 64, chi_lower: int = 32) -> dict:
    """max over theta_h of |expval(chi_modest) - expval(chi_lower)|, at
    every T, using whichever theta_h values have data at both chi levels
    for that particular T (two near-Clifford theta_h points are missing a
    few odd T values at chi=64 -- see consolidate.py docstring; they were
    never the worst-case theta at any T that *does* have full coverage, so
    dropping them only at those specific T points is a documented, not
    silent, gap rather than discarding whole T columns)."""
    n_theta = len(mps_table)
    worst = {}
    worst_theta = {}
    coverage = {}
    all_T = sorted({T for th_d in mps_table.values() for T in th_d.get(chi_modest, {})})
    for T in all_T:
        errs = {
            th: abs(mps_table[th][chi_modest][T] - mps_table[th][chi_lower][T])
            for th in mps_table
            if T in mps_table[th].get(chi_modest, {}) and T in mps_table[th].get(chi_lower, {})
        }
        if not errs:
            continue
        worst_th = max(errs, key=errs.get)
        worst[T] = errs[worst_th]
        worst_theta[T] = worst_th
        coverage[T] = f"{len(errs)}/{n_theta}"
    return {"worst_err_per_T": worst, "worst_theta_per_T": worst_theta, "coverage": coverage}


def determine_T_star(worst_err_per_T: dict, tol: float = ERROR_TOLERANCE) -> int:
    best_T = 0
    for T in sorted(worst_err_per_T):
        if worst_err_per_T[T] <= tol:
            best_T = T
        else:
            break
    return best_T


def available_tiers(table: dict, min_coverage: float = 0.5) -> list:
    """Budget/chi tiers present for at least min_coverage of the theta_h
    values in a consolidated table (either pp_table or mps_table) -- avoids
    hardcoding the tier list, so a partially-failed sweep (e.g. an Aer
    crash at one theta, as already happens at chi=64/theta=pi/2) degrades
    gracefully rather than raising a KeyError deep in worst_case_error_per_T."""
    from collections import Counter

    counts = Counter(tier for th_d in table.values() for tier in th_d)
    n_theta = len(table)
    return sorted(tier for tier, c in counts.items() if c >= min_coverage * n_theta)


def is_right_censored(worst_err_per_T: dict, T_c: int, tol: float = ERROR_TOLERANCE) -> bool:
    """True if T_c is a lower bound, not a real crossing: it equals the
    largest T we happened to test, and the error there was still under
    tolerance (so determine_T_star's scan never broke early -- it just ran
    out of T values to check, not because the gap exceeded tol)."""
    if not worst_err_per_T:
        return False
    max_T = max(worst_err_per_T)
    return T_c == max_T and worst_err_per_T[max_T] <= tol


def resource_scaling_curve(table: dict, tiers: list, tol: float = ERROR_TOLERANCE, reference=None) -> list[tuple]:
    """T_c at each tier, compared against a single best-available reference
    tier (defaults to the largest tier present) rather than each tier's
    nearest lower neighbor. Adjacent-pair comparison (tier[i] vs tier[i-1])
    was tried first and is noisy/non-monotonic for the Pauli-propagation
    term-cap axis: which specific Pauli strings survive truncation isn't
    smoothly ordered from one budget to the next, so neighboring budgets can
    happen to agree or disagree by chance. Comparing every tier against one
    fixed high-resource reference instead gives a strictly-decreasing error
    table (verified against the data) and is the standard way to report a
    numerical convergence study. The reference tier itself is excluded from
    the returned curve (nothing to compare it to), and its corresponding
    T_c value (reference vs the next-lower tier) is right-censored by
    whatever the largest T tested happens to be -- see caller/report for
    that caveat."""
    if reference is None:
        reference = tiers[-1]
    curve = []
    for tier in tiers:
        if tier == reference:
            continue
        res = worst_case_error_per_T(table, chi_modest=reference, chi_lower=tier)
        t_c = determine_T_star(res["worst_err_per_T"], tol)
        curve.append((tier, t_c, is_right_censored(res["worst_err_per_T"], t_c, tol)))
    return curve


def fit_log_scaling(curve: list[tuple]) -> tuple[float, float, float] | None:
    """Least-squares fit of T_c ~ a*ln(B) + b over the non-censored points of
    a resource_scaling_curve (a right-censored point is a lower bound on the
    true T_c, not a measurement of it, so including it in an ordinary-least-
    -squares fit would bias the slope toward matching a value that was never
    actually observed). Needs at least 2 non-censored points. Returns
    (a, b, R^2)."""
    clean = [(b, t) for b, t, censored in curve if not censored]
    if len(clean) < 2:
        return None
    budgets = np.array([b for b, _ in clean], dtype=float)
    t_c = np.array([t for _, t in clean], dtype=float)
    a, b0 = np.polyfit(np.log(budgets), t_c, 1)
    pred = a * np.log(budgets) + b0
    ss_res = np.sum((t_c - pred) ** 2)
    ss_tot = np.sum((t_c - t_c.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(a), float(b0), float(r2)


def fit_power_law(curve: list[tuple]) -> tuple[float, float, float] | None:
    """Alternative to fit_log_scaling: T_c ~ c * B^p, fit in log-log space
    (ln T_c = p*ln B + ln c). Same non-censored-only filtering. Returns
    (p, c, R^2) for comparison against the log-linear fit via AIC/BIC --
    with only ~6 points and one order of magnitude in B, a log fit and a
    shallow power law can look similar, and that should be reported
    honestly rather than assumed away."""
    clean = [(b, t) for b, t, censored in curve if not censored]
    if len(clean) < 2:
        return None
    budgets = np.array([b for b, _ in clean], dtype=float)
    t_c = np.array([t for _, t in clean], dtype=float)
    log_b, log_t = np.log(budgets), np.log(t_c)
    p, logc = np.polyfit(log_b, log_t, 1)
    pred = p * log_b + logc
    ss_res = np.sum((log_t - pred) ** 2)
    ss_tot = np.sum((log_t - log_t.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(p), float(np.exp(logc)), float(r2)


def _aicc(rss: float, n: int, k: int) -> float:
    """Small-sample-corrected AIC (AICc), appropriate here since n~6 is
    nowhere near the large-n regime plain AIC assumes."""
    if n - k - 1 <= 0:
        return float("inf")
    aic = n * np.log(rss / n) + 2 * k
    return aic + (2 * k * (k + 1)) / (n - k - 1)


def compare_log_vs_power_law(curve: list[tuple]) -> dict:
    """AICc comparison of T_c ~ a*ln(B)+b vs. T_c ~ c*B^p on the same
    non-censored points, fit and residuals computed in the *same* (linear
    T_c) space for a fair comparison (the power-law fit above is done in
    log-log space for fitting convenience, but residuals need to be
    evaluated on T_c itself, not ln T_c, to compare against the log-linear
    model's residuals on equal footing)."""
    clean = [(b, t) for b, t, censored in curve if not censored]
    n = len(clean)
    budgets = np.array([b for b, _ in clean], dtype=float)
    t_c = np.array([t for _, t in clean], dtype=float)

    log_fit = fit_log_scaling(curve)
    pow_fit = fit_power_law(curve)
    if log_fit is None or pow_fit is None:
        return {"n": n, "log": None, "power": None}

    a, b0, _ = log_fit
    pred_log = a * np.log(budgets) + b0
    rss_log = float(np.sum((t_c - pred_log) ** 2))

    p, c, _ = pow_fit
    pred_pow = c * budgets**p
    rss_pow = float(np.sum((t_c - pred_pow) ** 2))

    k = 2
    aicc_log = _aicc(rss_log, n, k)
    aicc_pow = _aicc(rss_pow, n, k)

    return {
        "n": n,
        "log": {"a": a, "b": b0, "rss": rss_log, "aicc": aicc_log},
        "power": {"p": p, "c": c, "rss": rss_pow, "aicc": aicc_pow},
        "preferred": "log" if aicc_log < aicc_pow else "power",
        "delta_aicc": abs(aicc_log - aicc_pow),
    }


def bootstrap_scaling_fit(
    table: dict, tiers: list, tol: float = ERROR_TOLERANCE, reference=None, n_boot: int = 2000, seed: int = 0
) -> dict:
    """Bootstrap over theta_h (resample the angle grid with replacement,
    n_boot times) to get confidence intervals on T_c per tier and on the
    fitted (a, b) -- the point-estimate curve alone doesn't say how much
    of the fit could be an artifact of which 17 thetas happened to be
    tested."""
    rng = np.random.default_rng(seed)
    thetas = list(table.keys())
    n_theta = len(thetas)

    tc_samples: dict = {}
    a_samples, b_samples = [], []
    for _ in range(n_boot):
        sample = rng.choice(n_theta, size=n_theta, replace=True)
        resampled = {i: table[thetas[j]] for i, j in enumerate(sample)}
        curve = resource_scaling_curve(resampled, tiers, tol, reference)
        for tier, t_c, censored in curve:
            if not censored:
                tc_samples.setdefault(tier, []).append(t_c)
        fit = fit_log_scaling(curve)
        if fit:
            a_samples.append(fit[0])
            b_samples.append(fit[1])

    def _ci(vals, lo=2.5, hi=97.5):
        arr = np.array(vals)
        return float(np.percentile(arr, lo)), float(np.median(arr)), float(np.percentile(arr, hi))

    tc_ci = {tier: _ci(vals) for tier, vals in tc_samples.items()}
    a_ci = _ci(a_samples) if a_samples else None
    b_ci = _ci(b_samples) if b_samples else None
    return {"n_boot": n_boot, "tc_ci": tc_ci, "a_ci": a_ci, "b_ci": b_ci}


def epsilon_sensitivity(table: dict, tiers: list, epsilons: list, reference=None) -> dict:
    """Recompute the full T_c(B) curve and its log-fit at several tolerance
    values -- all derivable from the already-computed error tables, no new
    simulation needed. Checks whether the fitted slope a is an artifact of
    the specific epsilon=0.02 threshold chosen."""
    out = {}
    for eps in epsilons:
        curve = resource_scaling_curve(table, tiers, eps, reference)
        fit = fit_log_scaling(curve)
        out[eps] = {"curve": curve, "fit": fit}
    return out


if __name__ == "__main__":
    mps_table = build_mps_table()
    pp_table = build_pp_table()

    result = worst_case_error_per_T(mps_table, chi_modest=64, chi_lower=32)
    T_star = determine_T_star(result["worst_err_per_T"])
    print(f"T* (chi=64 vs chi=32 self-consistency, tol={ERROR_TOLERANCE}) = {T_star}\n")
    print(f"{'T':>4} {'worst |err|':>12} {'worst theta_h':>14} {'coverage':>10}")
    for T in sorted(result["worst_err_per_T"]):
        e = result["worst_err_per_T"][T]
        th = result["worst_theta_per_T"][T]
        cov = result["coverage"][T]
        flag = "  <-- exceeds tol" if e > ERROR_TOLERANCE else ""
        print(f"{T:>4} {e:>12.4f} {th:>14.4f} {cov:>10}{flag}")

    result_16_32 = worst_case_error_per_T(mps_table, chi_modest=32, chi_lower=16)
    T_star_16_32 = determine_T_star(result_16_32["worst_err_per_T"])
    print(f"\n(cross-check) chi=32 vs chi=16 self-consistency T* = {T_star_16_32}")

    print("\n--- Resource scaling: T_c(B) across budget tiers ---")
    pp_tiers = available_tiers(pp_table)
    mps_tiers = available_tiers(mps_table)
    print(f"PP tiers found: {pp_tiers}")
    print(f"MPS tiers found: {mps_tiers}")
    pp_curve = resource_scaling_curve(pp_table, pp_tiers)
    mps_curve = resource_scaling_curve(mps_table, mps_tiers)
    print(f"Pauli propagation (term cap B, vs best-available reference {pp_tiers[-1]}):")
    for b, t, censored in pp_curve:
        print(f"  B={b:>9d}  T_c={t}{'  (right-censored, lower bound)' if censored else ''}")
    print(f"MPS (bond dimension chi, vs best-available reference {mps_tiers[-1]}):")
    for c, t, censored in mps_curve:
        print(f"  chi={c:>4d}  T_c={t}{'  (right-censored, lower bound)' if censored else ''}")

    pp_fit = fit_log_scaling(pp_curve)
    mps_fit = fit_log_scaling(mps_curve)
    if pp_fit:
        a, b0, r2 = pp_fit
        print(f"\nPP fit (non-censored points only): T_c ~ {a:.3f} * ln(B) + {b0:.3f}, R^2={r2:.3f}")
    if mps_fit:
        a, b0, r2 = mps_fit
        print(f"MPS fit (non-censored points only): T_c ~ {a:.3f} * ln(chi) + {b0:.3f}, R^2={r2:.3f}")

    print("\n--- Model comparison: log-linear vs. power law (PP axis) ---")
    cmp = compare_log_vs_power_law(pp_curve)
    if cmp["log"] and cmp["power"]:
        print(f"  log:   T_c ~ {cmp['log']['a']:.3f}*ln(B) + {cmp['log']['b']:.3f}   RSS={cmp['log']['rss']:.3f}  AICc={cmp['log']['aicc']:.3f}")
        print(f"  power: T_c ~ {cmp['power']['c']:.3g}*B^{cmp['power']['p']:.3f}      RSS={cmp['power']['rss']:.3f}  AICc={cmp['power']['aicc']:.3f}")
        print(f"  preferred by AICc: {cmp['preferred']} (Delta AICc = {cmp['delta_aicc']:.3f}; <2 is not meaningfully distinguishable with n={cmp['n']})")

    print("\n--- Bootstrap CI (theta resampling, 2000 draws) ---")
    boot = bootstrap_scaling_fit(pp_table, pp_tiers, n_boot=2000)
    if boot["a_ci"]:
        lo, med, hi = boot["a_ci"]
        print(f"  a: median={med:.3f}, 95% CI=[{lo:.3f}, {hi:.3f}]")
    if boot["b_ci"]:
        lo, med, hi = boot["b_ci"]
        print(f"  b: median={med:.3f}, 95% CI=[{lo:.3f}, {hi:.3f}]")
    for tier in sorted(boot["tc_ci"]):
        lo, med, hi = boot["tc_ci"][tier]
        print(f"  T_c(B={tier}): median={med:.1f}, 95% CI=[{lo:.1f}, {hi:.1f}]")

    print("\n--- Sensitivity to tolerance epsilon ---")
    sens = epsilon_sensitivity(pp_table, pp_tiers, [0.01, 0.02, 0.03, 0.05])
    for eps, d in sens.items():
        fit = d["fit"]
        fit_str = f"a={fit[0]:.3f}, b={fit[1]:.3f}, R^2={fit[2]:.3f}" if fit else "insufficient non-censored points"
        tc_list = [(b, t, c) for b, t, c in d["curve"]]
        print(f"  eps={eps}: T_c curve={tc_list}  fit: {fit_str}")
