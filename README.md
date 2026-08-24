# Classical simulability of the 127-qubit kicked-Ising circuit

BlueQubit take-home: reproduce the Floquet kicked-Ising dynamics from Kim et
al. 2023 (*Nature* 618, 500 — "Evidence for the utility of quantum computing
before fault tolerance") classically, and find the largest Trotter step
count T reproducible to within 2% absolute error, using modest compute,
across the RX-angle range used in the paper.

**Answer: T\* = 4.** See `report/report.pdf` for the full writeup, plots,
and reasoning.

## Setup

```
pip install -r requirements.txt
```

## Layout

- `src/topology.py` — the real 127-qubit IBM Eagle heavy-hex coupling map
  (pulled from Qiskit's `FakeSherbrooke`), plus a bandwidth-reducing qubit
  ordering for the MPS method.
- `src/circuit.py` — shared Trotter-circuit definition used by all methods.
- `src/pauli_prop.py` — sparse Pauli propagation (Heisenberg-picture operator
  backpropagation with truncation), built from scratch.
- `src/mps_sim.py` — Matrix Product State simulation via Qiskit Aer's
  built-in `matrix_product_state` backend, with exact light-cone
  restriction.
- `src/exact_sim.py` — exact, light-cone-restricted statevector ground
  truth, plus exact stabilizer simulation at the two Clifford theta_h
  points (0, pi/2) — used to validate both methods.
- `src/sweep.py` — runs the theta_h x T x resource-budget sweep for both
  methods (parallelized across theta_h). Produces `results/pauli_prop_q62.json`
  and `results/mps_q62.json`.
- `src/fine_sweep.py` / `src/fine_sweep_retry.py` — a denser T=1..10 MPS
  sweep at chi=16/32/64 run after the coarse sweep showed the interesting
  behavior happens earlier than the coarse T grid could resolve; the retry
  variant uses lower process concurrency, which proved far more stable
  against Aer's `matrix_product_state` backend (see caveats in the report).
  Produces `results/mps_fine_q62.json`.
- `src/retry_missing_mps.py` — one-off sequential backfill for a handful of
  coarse-grid points that crashed under concurrency.
- `src/secondary_check.py` — robustness check of T* on 5 qubits other than
  the paper's qubit 62. Produces `results/secondary_qubits.json`.
- `src/consolidate.py` — merges every data source (coarse MPS, fine MPS,
  exact stabilizer simulation at the Clifford endpoints) into one lookup
  table, documenting the few points where Aer's MPS backend was
  unrecoverable and how they were substituted.
- `src/analysis.py` — turns the consolidated table into the T*
  determination (chi=64-vs-chi=32 self-consistency, worst case over the
  full theta_h grid).
- `src/make_plots.py` — generates the report's figures.
- `src/bluequbit_extended.py` — optional extended validation: pushes the
  theta_h=pi/4 bond-dimension spot check (Fig. 4) out to chi=256/512/1024
  on BlueQubit's `mps.gpu` device (real GPU credits — the 6-job run used
  for the report cost $4.86 total). Requires `pip install bluequbit` and
  `BLUEQUBIT_API_TOKEN` set in the environment (never write the token to a
  file). Produces `results/bluequbit_extended.json`; not required to
  reproduce T*, which is determined entirely from the chi<=64 local runs —
  this is corroborating evidence characterizing how hard the hard region
  really is, not part of the "modest resources" claim itself.
- `tests/` — correctness tests: Pauli propagation and MPS vs. exact
  statevector on small systems and on the real 127-qubit topology, the
  independently-rederived RZZ Clifford table vs. Qiskit's gate matrix, and
  stabilizer-vs-exact at the Clifford points. Run with `pytest tests/`
  (36 tests).
- `results/` — sweep output (JSON) and figures (`results/figures/`).
- `report/` — report source (`report.html`) and rendered PDF.

## Reproducing

```
python3 -m pytest tests/                          # correctness checks (36 tests)
python3 src/sweep.py --method both                 # coarse theta x T x budget sweep (T up to 24)
python3 src/fine_sweep.py                            # dense T=1..10 MPS sweep
python3 src/fine_sweep_retry.py                        # backfill any crashed points (rerun until 0 missing)
python3 src/secondary_check.py                           # robustness check on other qubits
python3 src/analysis.py                                   # prints T* and the error table
python3 src/make_plots.py                                  # regenerates results/figures/*.png
```

Note: Qiskit Aer's `matrix_product_state` backend proved unreliable under
high process concurrency in this qiskit-aer version (0.17.2) — it can
crash unpredictably regardless of thread/process limits set. The scripts
above use low concurrency and automatic retry where this was observed; a
handful of points (documented in `src/consolidate.py`) were ultimately
filled via exact stabilizer simulation or cross-checked Pauli-propagation
values instead of MPS.

Note: `exact_sim.exact_expectation` (light-cone-restricted exact
statevector) is only tractable up to about T=4 on the real 127-qubit
topology (19-qubit lightcone). T=5 already needs a 31-qubit/~34GB
statevector, which pushed this machine into swap and ran for hours before
being killed during development — a real instance of the exact
tractability cliff the module's docstring describes. Tests are capped at
T=4 deliberately; don't raise it without checking lightcone size first via
`exact_sim.lightcone_qubits`.

To regenerate the PDF report from `report/report.html`:

```
pip install weasyprint
python3 -m weasyprint report/report.html report/report.pdf
```
