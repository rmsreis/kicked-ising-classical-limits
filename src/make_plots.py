"""Generates the report figures from the consolidated sweep data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

from analysis import (
    ERROR_TOLERANCE,
    available_tiers,
    determine_T_star,
    fit_log_scaling,
    resource_scaling_curve,
    worst_case_error_per_T,
)
from consolidate import build_mps_table, build_pp_table

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Publication style: Times New Roman throughout (text and, via the STIX
# mathtext fontset, math -- STIX is metric-compatible with Times so labels
# like $\theta_h$ don't visually clash with the surrounding serif text).
# No in-plot titles -- panel content is identified by (a)/(b)/... labels
# instead, with the descriptive text moved into the LaTeX caption, which is
# the convention this journal (and APS journals generally) expects.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "lines.linewidth": 1.3,
    "lines.markersize": 5,
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
})


def _panel_label(ax, label):
    """Bold (a)/(b)/... panel label at the top-left, axes-fraction
    coordinates -- the standard APS/PRX convention for identifying
    sub-panels once in-plot titles are removed."""
    ax.text(
        -0.14, 1.05, label, transform=ax.transAxes,
        fontsize=12, fontweight="bold", va="bottom", ha="right",
    )


def fig_expval_vs_theta(mps_table):
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    thetas = sorted(mps_table)
    for T, style in [(1, "o-"), (4, "s-"), (10, "^-"), (24, "d-")]:
        ys = [mps_table[th][64].get(T, np.nan) for th in thetas]
        ax.plot(thetas, ys, style, label=f"$T={T}$", markersize=4)
    ax.set_xlabel(r"RX angle $\theta_h$ (rad)")
    ax.set_ylabel(r"$\langle Z_{62} \rangle$")
    ax.legend(frameon=False)
    ax.set_xlim(0, np.pi / 2)
    _panel_label(ax, "(a)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "expval_vs_theta.png")
    plt.close(fig)


def fig_error_vs_T(mps_table):
    r6432 = worst_case_error_per_T(mps_table, 64, 32)
    r3216 = worst_case_error_per_T(mps_table, 32, 16)
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    T1 = sorted(r6432["worst_err_per_T"])
    T2 = sorted(r3216["worst_err_per_T"])
    ax.plot(T1, [r6432["worst_err_per_T"][t] for t in T1], "o-", label=r"$|\chi{=}64-\chi{=}32|$")
    ax.plot(T2, [r3216["worst_err_per_T"][t] for t in T2], "s-", label=r"$|\chi{=}32-\chi{=}16|$")
    ax.axhline(ERROR_TOLERANCE, color="crimson", linestyle="--", label=r"$2\%$ tolerance")
    T_star = determine_T_star(r6432["worst_err_per_T"])
    ax.axvline(T_star, color="gray", linestyle=":", label=fr"last $T$ with $|\chi{{=}}64-\chi{{=}}32|\leq\varepsilon$")
    ax.set_xlabel(r"Trotter steps $T$")
    ax.set_ylabel("worst-case absolute gap")
    ax.set_yscale("log")
    # Below the 2% line, right of T=5, the axes are empty; extending the
    # bottom of the y-range gives the legend room there.
    ax.set_ylim(bottom=0.003, top=0.12)
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    _panel_label(ax, "(b)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "error_vs_T.png")
    plt.close(fig)
    return T_star


def fig_pp_resource_cost(pp_table_raw):
    import json

    raw = json.loads((RESULTS_DIR / "pauli_prop_q62.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    thetas_to_show = [0.1963, 0.4909, 0.7854, 0.9817]
    for th in thetas_to_show:
        for r in raw:
            if abs(r["theta_h"] - th) < 1e-3 and r["budget_terms"] == 100000:
                axes[0].plot(range(len(r["n_terms"])), r["n_terms"], label=fr"$\theta_h={th:.2f}$")
                axes[1].plot(range(len(r["expval"])), r["expval"], label=fr"$\theta_h={th:.2f}$")
    axes[0].set_xlabel(r"Trotter step $T$")
    axes[0].set_ylabel("Pauli terms retained")
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].set_xlabel(r"Trotter step $T$")
    axes[1].set_ylabel(r"$\langle Z_{62}\rangle$ estimate")
    axes[1].legend(frameon=False, fontsize=7.5)
    _panel_label(axes[0], "(a)")
    _panel_label(axes[1], "(b)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pp_resource_cost.png")
    plt.close(fig)


def fig_chi_convergence_pi4():
    """theta_h=pi/4 spot check, chi=64..1024, T=6 and T=8 -- local Aer CPU
    (chi<=256) plus BlueQubit mps.gpu (chi=256..1024, real GPU credits,
    $4.86 total) pushing 4x past the local ceiling. Two independent MPS
    implementations, plotted separately since they disagree slightly at
    matched nominal chi (different internal truncation details -- see
    report) but agree on the *trend*: T=6 gaps shrink ~3x per chi-doubling
    (converging), T=8 gaps barely shrink even at chi=1024 (not converged)."""
    import json

    bq = json.loads((RESULTS_DIR / "bluequbit_extended.json").read_text())
    aer_chi = [64, 128, 256]
    aer_T6 = [0.5235, 0.50057, 0.49226]
    aer_T8 = [0.6465, 0.60845, 0.56323]

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    panel_letters = ["(c)", "(d)"]
    for ax, T, aer_y, letter in zip(axes, [6, 8], [aer_T6, aer_T8], panel_letters):
        bq_chi = sorted(r["chi"] for r in bq if r["T"] == T)
        bq_y = [next(r["expval"] for r in bq if r["T"] == T and r["chi"] == c) for c in bq_chi]
        ax.plot(aer_chi, aer_y, "o-", label="local Aer CPU")
        ax.plot(bq_chi, bq_y, "s-", label="BlueQubit mps.gpu")
        ax.set_xscale("log", base=2)
        ax.set_xlabel(r"bond dimension $\chi$")
        ax.legend(frameon=False, fontsize=7.5)
        _panel_label(ax, letter)
    axes[0].set_ylabel(r"$\langle Z_{62}\rangle$ estimate")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "chi_convergence_pi4.png")
    plt.close(fig)


def t_val_depth() -> int:
    import exact_dataset

    return max(exact_dataset.load())


def exact_validated_depths(pp_table) -> dict:
    """{cap: T_val} against the exact ladder; empty if the ladder is absent."""
    import exact_dataset
    from exact_comparison import load_pauli

    if not exact_dataset.DATASET.exists():
        return {}
    pauli = load_pauli()
    out = {}
    for cap in sorted({b for (_, b, _) in pauli}):
        est = {(T, k): v for (th, b, T), v in pauli.items() if b == cap
               for k in [int(round(th / (np.pi / 32)))]}
        out[cap] = exact_dataset.score(est)["T_val"]
    return out


def fig_tc_vs_budget(pp_table, mps_table):
    """T_c(B) traced across budget tiers for both independent methods
    (each tier compared against its best-available reference tier, not its
    adjacent neighbor -- see resource_scaling_curve docstring for why), with
    a fitted T_c ~ a*ln(B) + b overlaid on the non-censored Pauli-propagation
    points -- this is the resource-scaling result, not a restated
    single-point T*. Right-censored points (error never exceeded tolerance
    within the tested T range, so T_c is a lower bound, not a measurement)
    are drawn as upward-pointing triangles to distinguish them from real
    crossings."""
    pp_tiers = available_tiers(pp_table)
    mps_tiers = available_tiers(mps_table)
    pp_curve = resource_scaling_curve(pp_table, pp_tiers)
    mps_curve = resource_scaling_curve(mps_table, mps_tiers)
    pp_fit = fit_log_scaling(pp_curve)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))

    b_clean = [(b, t) for b, t, c in pp_curve if not c]
    b_cens = [(b, t) for b, t, c in pp_curve if c]
    if b_clean:
        axes[0].plot(*zip(*b_clean), "o", label=r"$T_{\rm cons}$ (vs. $B{=}10^6$ tier)")
    if b_cens:
        axes[0].plot(*zip(*b_cens), "^", color="gray", label=r"$T_{\rm cons}$ (censored, lower bound)")
    if pp_fit:
        a, b0, r2 = pp_fit
        all_b = [b for b, _, _ in pp_curve]
        xs = np.geomspace(min(all_b), max(all_b), 100)
        axes[0].plot(xs, a * np.log(xs) + b0, "--", color="crimson", label=fr"fit: $a$={a:.2f}, $b$={b0:.2f}")
    # Exact-referenced validated depth of every cap, the reference tier included,
    # from the released ladder (results/exact_reference_q62.csv).
    t_val = exact_validated_depths(pp_table)
    if t_val:
        axes[0].plot(*zip(*sorted(t_val.items())), "D", mfc="none", mec="black", ms=5.5, mew=0.9,
                     label=fr"$T_{{\rm val}}$ (vs. exact, $T\leq{t_val_depth()}$)")
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"Pauli-propagation term cap $B$")
    axes[0].set_ylabel(r"$T_{\rm cons}(B,\varepsilon{=}0.02;B_{\rm ref})$")
    axes[0].legend(frameon=False, fontsize=7)
    _panel_label(axes[0], "(a)")

    c_clean = [(c, t) for c, t, cens in mps_curve if not cens]
    c_cens = [(c, t) for c, t, cens in mps_curve if cens]
    if c_clean:
        axes[1].plot(*zip(*c_clean), "s", color="darkorange", label=r"$T_{\rm cons}$ (vs. $\chi{=}128$ tier)")
    if c_cens:
        axes[1].plot(*zip(*c_cens), "^", color="gray", label=r"$T_{\rm cons}$ (censored)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel(r"MPS bond dimension $\chi$")
    axes[1].set_ylabel(r"$T_{\rm cons}(\chi,\varepsilon{=}0.02;\chi_{\rm ref})$")
    axes[1].set_yticks([4, 5])
    axes[1].set_ylim(3.5, 5.5)
    axes[1].legend(frameon=False, fontsize=7, loc="upper left")
    _panel_label(axes[1], "(b)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "tc_vs_budget.png")
    plt.close(fig)
    return pp_curve, mps_curve, pp_fit


def fig_mechanism(pp_table):
    """dropped_mass vs. self-consistency error, log-log, colored by T --
    shows the per-T power-law structure found in mechanism.py (strong
    within a fixed T, weaker when naively pooled across T), plus the
    the y=x line err = dropped_mass as an empirical envelope. It is not a
    rigorous bound: later RX layers can amplify the l1 mass of a discarded
    string, so the additive argument does not hold."""
    from mechanism import _collect_triples, _load_raw_pp, build_dropped_mass_table, fit_pooled_and_per_T
    from analysis import available_tiers

    raw = _load_raw_pp()
    dm_table = build_dropped_mass_table(raw)
    pp_tiers = available_tiers(pp_table)
    rows = _collect_triples(pp_table, dm_table, pp_tiers)
    fit_result = fit_pooled_and_per_T(rows)

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    show_T = [5, 7, 9, 12, 17, 20]
    cmap = plt.cm.viridis
    for i, T in enumerate(show_T):
        pts = [r for r in fit_result["rows"] if r["T"] == T]
        if not pts:
            continue
        dm = np.array([p["dm_b"] for p in pts])
        err = np.array([p["err"] for p in pts])
        color = cmap(i / max(1, len(show_T) - 1))
        ax.scatter(dm, err, s=10, color=color, alpha=0.7, label=fr"$T={T}$")

    xs = np.geomspace(1e-4, 1.0, 50)
    ax.plot(xs, xs, "k--", linewidth=1, label="err = dropped mass\n(empirical envelope, not a bound)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("cumulative dropped Pauli-weight mass")
    ax.set_ylabel("self-consistency error")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mechanism.png")
    plt.close(fig)
    return fit_result


def export_manuscript_figures():
    """Writes the figures under the file names the manuscript includes
    (report/figures/Figure_{1,3,4}.png). Figure 1 is panels (a) and (b)
    side by side. Skipped when the local-only report/ folder is absent."""
    from PIL import Image

    report_dir = Path(__file__).resolve().parents[1] / "report"
    if not report_dir.is_dir():
        return
    out = report_dir / "figures"
    out.mkdir(exist_ok=True)
    panels = [Image.open(FIG_DIR / n).convert("RGB") for n in ("expval_vs_theta.png", "error_vs_T.png")]
    height = max(im.height for im in panels)
    combined = Image.new("RGB", (sum(im.width for im in panels), height), "white")
    x = 0
    for im in panels:
        combined.paste(im, (x, height - im.height))
        x += im.width
    combined.save(out / "Figure_1.png", dpi=(400, 400))
    for src, dst in [("tc_vs_budget.png", "Figure_3.png"), ("mechanism.png", "Figure_4.png")]:
        Image.open(FIG_DIR / src).save(out / dst, dpi=(400, 400))


if __name__ == "__main__":
    mps_table = build_mps_table()
    pp_table = build_pp_table()
    fig_expval_vs_theta(mps_table)
    T_star = fig_error_vs_T(mps_table)
    fig_pp_resource_cost(pp_table)
    fig_chi_convergence_pi4()
    pp_curve, mps_curve, pp_fit = fig_tc_vs_budget(pp_table, mps_table)
    fig_mechanism(pp_table)
    export_manuscript_figures()
    print(f"Figures written to {FIG_DIR}, T*={T_star}")
    print(f"PP T_c(B) curve: {pp_curve}")
    print(f"MPS T_c(chi) curve: {mps_curve}")
    print(f"PP fit T_c ~ a*ln(B)+b: {pp_fit}")
