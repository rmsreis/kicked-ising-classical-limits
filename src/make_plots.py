"""Generates the report figures from the consolidated sweep data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

from analysis import ERROR_TOLERANCE, determine_T_star, worst_case_error_per_T
from consolidate import build_mps_table, build_pp_table

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


def fig_expval_vs_theta(mps_table):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    thetas = sorted(mps_table)
    for T, style in [(1, "o-"), (4, "s-"), (10, "^-"), (24, "d-")]:
        ys = [mps_table[th][64].get(T, np.nan) for th in thetas]
        ax.plot(thetas, ys, style, label=f"T={T}", markersize=4)
    ax.set_xlabel(r"RX angle $\theta_h$ (rad)")
    ax.set_ylabel(r"$\langle Z_{62} \rangle$")
    ax.set_title(r"$\langle Z_{62}\rangle$ vs $\theta_h$ ($\chi=64$, T$\geq$6 not converged)")
    ax.legend(fontsize=8)
    ax.set_xlim(0, np.pi / 2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "expval_vs_theta.png")
    plt.close(fig)


def fig_error_vs_T(mps_table):
    r6432 = worst_case_error_per_T(mps_table, 64, 32)
    r3216 = worst_case_error_per_T(mps_table, 32, 16)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    T1 = sorted(r6432["worst_err_per_T"])
    T2 = sorted(r3216["worst_err_per_T"])
    ax.plot(T1, [r6432["worst_err_per_T"][t] for t in T1], "o-", label=r"$|\chi{=}64-\chi{=}32|$ (worst $\theta_h$)")
    ax.plot(T2, [r3216["worst_err_per_T"][t] for t in T2], "s-", label=r"$|\chi{=}32-\chi{=}16|$ (worst $\theta_h$)")
    ax.axhline(ERROR_TOLERANCE, color="crimson", linestyle="--", label="2% tolerance")
    T_star = determine_T_star(r6432["worst_err_per_T"])
    ax.axvline(T_star, color="gray", linestyle=":", label=f"T*={T_star}")
    ax.set_xlabel("Trotter steps T")
    ax.set_ylabel("worst-case absolute error over " + r"$\theta_h$ grid")
    ax.set_title("MPS self-consistency error vs T")
    ax.legend(fontsize=8)
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "error_vs_T.png")
    plt.close(fig)
    return T_star


def fig_pp_resource_cost(pp_table_raw):
    import json

    raw = json.loads((RESULTS_DIR / "pauli_prop_q62.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    thetas_to_show = [0.1963, 0.4909, 0.7854, 0.9817]
    for th in thetas_to_show:
        for r in raw:
            if abs(r["theta_h"] - th) < 1e-3 and r["budget_terms"] == 100000:
                axes[0].plot(range(len(r["n_terms"])), r["n_terms"], label=fr"$\theta_h$={th:.2f}")
                axes[1].plot(range(len(r["expval"])), r["expval"], label=fr"$\theta_h$={th:.2f}")
    axes[0].set_xlabel("Trotter step T")
    axes[0].set_ylabel("# Pauli terms retained")
    axes[0].set_title("Pauli propagation term count\n(budget cap = 100,000)")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("Trotter step T")
    axes[1].set_ylabel(r"$\langle Z_{62}\rangle$ estimate")
    axes[1].set_title("Pauli propagation expectation value\n(budget cap = 100,000)")
    axes[1].legend(fontsize=7)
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

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), sharey=True)
    for ax, T, aer_y in zip(axes, [6, 8], [aer_T6, aer_T8]):
        bq_chi = sorted(r["chi"] for r in bq if r["T"] == T)
        bq_y = [next(r["expval"] for r in bq if r["T"] == T and r["chi"] == c) for c in bq_chi]
        ax.plot(aer_chi, aer_y, "o-", label="local Aer CPU")
        ax.plot(bq_chi, bq_y, "s-", label="BlueQubit mps.gpu")
        ax.set_xscale("log", base=2)
        ax.set_xlabel(r"bond dimension $\chi$")
        ax.set_title(f"T={T}")
        ax.legend(fontsize=7.5)
    axes[0].set_ylabel(r"$\langle Z_{62}\rangle$ estimate")
    fig.suptitle(r"Bond-dimension convergence at $\theta_h=\pi/4$, two MPS implementations", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "chi_convergence_pi4.png")
    plt.close(fig)


if __name__ == "__main__":
    mps_table = build_mps_table()
    pp_table = build_pp_table()
    fig_expval_vs_theta(mps_table)
    T_star = fig_error_vs_T(mps_table)
    fig_pp_resource_cost(pp_table)
    fig_chi_convergence_pi4()
    print(f"Figures written to {FIG_DIR}, T*={T_star}")
