# Truncated simulations of the 127-qubit kicked-Ising circuit, graded against exact values

This repository computes numerically exact values of $\langle Z_{62}\rangle$
for the 127-qubit heavy-hex kicked-Ising circuit of Kim et al. (*Nature*
618, 500, 2023) at every depth from T = 1 to 10 and all 17 angles
$\theta_h = k\pi/32$. It uses them to grade truncated classical simulations,
and the convergence tests people use to trust those simulations, at a
tolerance of 0.02.

Paper: R. dos Reis, *When convergence tests mislead: Truncated simulations
of the 127-qubit kicked-Ising circuit graded against exact values through
ten steps*, [arXiv:2612.39638](https://arxiv.org/abs/2612.39638) (2026).

![Overview: the exact split, a convergence test, and three methods at T = 10](results/figures/schematic.png)

## Main results

- **Agreement between runs is a weak check.** When two Pauli term caps differ
  by less than a factor of two, the runs that agree are wrong as often as all
  runs (65%). Stopping at the first agreement on all 16 caps gives a wrong
  answer at 5 of the 6 depths from T = 5 to 10, with two or three runs.
- **No Pauli truncation passes every depth through T = 10.** Neither 16 term
  caps up to $10^6$ nor a published coefficient-threshold code down to
  $\delta = 3\times10^{-5}$ does. At T = 10 the largest cap and the tightest
  threshold are further from the exact value than some cheaper runs.
- **A belief-propagation (BP) tensor network does.** At bond dimension
  $\chi = 64$ it stays within 0.02 through T = 10, for 2.4 core-hours.
- **Agreement with that network screens the Pauli runs well.** On three
  single-site observables it accepted all 47 accurate Pauli grids and
  rejected all 69 inaccurate ones.
- **Accuracy at T = 10 does not carry to T = 20.** There the two largest
  caps agree with each other to 0.009 but give 0.230 and 0.234 at
  $7\pi/32$, where five published results lie between 0.509 and 0.537. The
  network at $\chi = 64$ is up to 0.12 above every published result, and at
  $\chi = 128$ up to 0.07 above.

Maximum error over the 17 angles for $\langle Z_{62}\rangle$ (bold exceeds 0.02):

| Method | T=5 | T=6 | T=7 | T=8 | T=9 | T=10 |
|---|---|---|---|---|---|---|
| Pauli cap $10^5$ | 0.0030 | 0.0085 | **0.037** | 0.019 | **0.063** | **0.036** |
| Pauli cap $10^6$ | 0.0029 | 0.0043 | 0.012 | **0.022** | 0.0088 | **0.030** |
| Threshold code, $\delta=10^{-4}$ | 0.0025 | 0.0038 | 0.0074 | 0.019 | 0.016 | **0.027** |
| BP network, $\chi=64$ | <1e-10 | <1e-10 | 2e-5 | 0.0047 | 0.0094 | 0.016 |
| MPS (Qiskit Aer), $\chi=64$ | 0.0060 | **0.093** | **0.226** | **0.319** | **0.307** | **0.327** |

The same tests on $\langle Z_{53}\rangle$, $\langle Z_{26}\rangle$ (through
T = 9) and the two-site $\langle Z_{62}Z_{63}\rangle$ (through T = 8) show
that the depth a method can be trusted to changes from one observable to
the next.

## The exact values

All 17 × 10 values are in
[`results/exact_reference_q62.csv`](results/exact_reference_q62.csv). To score
your own method, write a CSV with columns `T,theta_h,expval` and run

```
python src/exact_dataset.py score my_results.csv
```

It prints the maximum error at each depth and the deepest depth reached
without exceeding the tolerance.

**How they are computed.** The circuit is split into h Heisenberg steps,
kept as an untruncated Pauli expansion, and s Schrödinger steps, and the two
parts are contracted. Through T = 8 the Schrödinger part is an MPS on the
light cone ([`src/hybrid_exact.py`](src/hybrid_exact.py)). At T = 9 and 10
each Pauli term is contracted exactly as a tensor network with cotengra
([`src/tn_exact.py`](src/tn_exact.py)). The T = 10 grid took 19 core-hours
plus 6 for the contraction-order search; T = 11 would cost about
$4\times10^5$ times more.

**How they are checked.** Different splits of the same depth agree to about
$10^{-10}$ at the points checked. At T = 9 the values agree with those
published by Begušić, Gray and Chan (*Sci. Adv.* 10, eadk4321, 2024) to
$1.8\times10^{-5}$ across the 17 angles.

## Setup

Use Python 3.10 to 3.12 (the pinned packages have no Python 3.14 wheels):

```
pip install -r requirements.txt
python -m pytest tests/
```

The exact calculation at T = 9 and 10 also needs
`pip install cotengra cotengrust kahypar autoray`, preferably in a separate
environment.

## Reproducing the results

**From the saved results (minutes):**

```
python src/stopping.py              # stopping rules, coverage figure, results/stopping.json
python src/convergence_tests.py     # how often a convergence test is right
python src/exact_comparison.py      # every Pauli cap and MPS tier against the exact values
python src/external_methods.py      # published methods and the threshold code against the exact values
python src/twenty_steps.py          # T = 20 against published values
python src/schematic.py             # overview figure
```

**Recomputing (hours to days; single-threaded BLAS avoids thrashing):**

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# Exact values
python src/hybrid_exact.py 7 --splits 4                       # T = 7, about 5 minutes
python src/hybrid_exact.py 8 --splits 4                       # T = 8, 72 core-hours (split angles with --angles)
python src/tn_exact.py 9 --h 3 --workers 6                    # T = 9, 3.5 core-hours
python src/tn_exact.py 10 --h 3 --workers 6 --repeats 256     # T = 10, about a day
python src/exact_dataset.py build                             # collect them into the CSV

# Truncated methods
python src/sweep.py --method both                             # Pauli caps and MPS
python src/budget_sweep.py && python src/budget_sweep_2.py    # more Pauli caps
python src/bp_tn.py --chis 16,32,64 --tmin 5                  # BP network, T = 5 to 10
python src/bp_tn.py --chis 32,64 --tmin 11 --tmax 20 --workers 4   # BP network at T = 20

# Other observables and the gate-order study
for q in 53 26; do
  python src/qubit_study.py run --qubit $q
  for T in 5 6 7 8 9; do python src/tn_exact.py $T --h 3 --qubit $q --workers 5; done
  python src/bp_tn.py --lightcone --qubit $q --chis 0,32,64,128 --tmin 5 --tmax 9 --workers 3
  python src/qubit_study.py score --qubit $q
done
python src/extension_runs.py exact
python src/extension_runs.py pair --workers 4
python src/extension_runs.py order --workers 3
```

The longer runs resume where they stopped; add `--fresh` to
`extension_runs.py` to start over.

**External code and data, not included here:**

- The coefficient-threshold code is
  [tbegusic/spd](https://github.com/tbegusic/spd) (GPL-3.0). Clone it
  elsewhere and run
  `python src/spd_external.py --spd-path /path/to/spd --depths 5,6,7,8,9,10 --thresholds 1e-3,3e-4,1e-4,3e-5`.
- The T = 20 values of Tindall et al. come from
  [JoeyT1994/BP-TNS-Data](https://github.com/JoeyT1994/BP-TNS-Data), which
  states no licence. Download `Z62TrotterSteps20BPTNS.npz` into
  `results/external/`; `twenty_steps.py` skips those columns without it.
- The BlueQubit MPS checks (`src/ground_truth_check.py`,
  `src/chi128_bluequbit_sweep.py`, `src/bluequbit_extended.py`) use paid
  cloud credits and read `BLUEQUBIT_API_TOKEN` from the environment. Never
  write the token to a file.

## What is where

| Path | Contents |
|---|---|
| `src/circuit.py`, `src/topology.py` | The circuit and the 127-qubit heavy-hex coupling map |
| `src/pauli_prop.py` | Sparse Pauli propagation with a term cap |
| `src/mps_sim.py` | MPS simulation with Qiskit Aer on the light cone |
| `src/bp_tn.py` | Tensor-network state with simple-update truncation and BP readout |
| `src/exact_sim.py` | Exact statevector (T ≤ 4) and stabilizer checks at the Clifford angles |
| `src/hybrid_exact.py`, `src/tn_exact.py`, `src/exact_dataset.py` | The exact values and the scoring script |
| `src/convergence_tests.py`, `src/stopping.py` | Convergence tests, stopping rules and the lost-norm rule |
| `src/extension_runs.py` | Two-site test and gate-order study |
| `src/error_bound.py`, `src/norm_sweep.py`, `src/mechanism.py` | Discarded-mass bound and lost operator norm |
| `src/schematic.py`, `src/figstyle.py` | The two paper figures and their shared style |
| `results/` | All simulation output (JSON, CSV) and the two paper figures in `results/figures/` |
| `tests/` | Correctness tests against exact results on small systems and the real topology |

The remaining scripts in `src/` produced the original workstation
comparison (MPS at $\chi \le 64$ against the $10^5$ cap), the BlueQubit
checks and older exploratory plots (`src/make_plots.py`, which writes them
to `results/figures/`; they are not kept in the repository).

## Known issues

- Qiskit Aer's `matrix_product_state` backend (0.17.1) can crash under high
  process concurrency. The scripts use low concurrency and retry; the
  points that never completed are documented in `src/consolidate.py`.
- The exact statevector check is only tractable to T = 4 on the full
  topology: T = 5 needs a 31-qubit state of about 34 GB.

## How to cite

If you use this code or the exact values, please cite the paper and the
archived release:

```bibtex
@misc{dosreis2026convergence,
  author        = {dos Reis, Roberto},
  title         = {When convergence tests mislead: Truncated simulations of the
                   127-qubit kicked-{Ising} circuit graded against exact values
                   through ten steps},
  year          = {2026},
  eprint        = {2612.39638},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}

@software{dosreis2026kickedising,
  author    = {dos Reis, Roberto},
  title     = {Exact reference values and truncated classical simulations of the
               127-qubit kicked-{Ising} circuit: code and data},
  year      = {2026},
  version   = {v1.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25512282}
}
```

v1.1.0 is the version the paper uses, including the stopping-rule, two-site
and gate-order analyses. The original single-site benchmark is v1.0.0
([10.5281/zenodo.25340684](https://doi.org/10.5281/zenodo.25340684)), and
[10.5281/zenodo.25340683](https://doi.org/10.5281/zenodo.25340683) always
points to the latest version. If you use the published values in
`results/external/`, please also cite Begušić, Gray and Chan, *Sci. Adv.*
**10**, eadk4321 (2024).

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Roberto Reis.
