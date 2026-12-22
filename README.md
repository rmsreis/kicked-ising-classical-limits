# Classical simulability of the 127-qubit kicked-Ising circuit

Repository to reproduce the Floquet kicked-Ising dynamics from Kim et
al. 2023 (*Nature* 618, 500 — "Evidence for the utility of quantum computing
before fault tolerance") classically, and find the largest Trotter step
count T reproducible to within 2% absolute error, using modest compute,
across the RX-angle range used in the paper.

**Answer: sparse Pauli propagation capped at $10^5$ terms is within 2% of
the exact value on the full 17-angle grid through T = 6, and fails at T = 7**
(maximum error 0.0030, 0.0085, 0.037, 0.019, 0.063, 0.036 at T = 5 to 10; it
passes again at T = 8, which does not extend the contiguous validated depth). MPS at
$\chi=64$ is within 0.0060 at T = 5 on its completed angles and off by
0.093 at T = 6.

Numerically exact values are available at every depth through T = 10, all computed
here. The last h steps are propagated in the Heisenberg picture as an
untruncated Pauli expansion and the first s steps in the Schrödinger
picture, and the two are contracted. Through T = 8 the
Schrödinger part is an MPS with a singular-value cutoff of $10^{-16}$ on the relevant light cone
(`src/hybrid_exact.py`); different splits (h, s) of the same depth agree to
about $10^{-10}$ at the points checked. At T = 7 the (3, 4) contraction
checks the (4, 3) grid at $7\pi/32$ and $\pi/4$. The T = 7 grid takes about 5 minutes on one core and the
T = 8 grid took 72 core-hours. At T = 9 and 10 the state is too entangled
for that, so each of the 48 terms of the h = 3 expansion is contracted
exactly as a tensor network with cotengra (`src/tn_exact.py`): 3.5
core-hours for the T = 9 grid, and 19 core-hours plus a 6 core-hour search
for contraction orders at T = 10. This route agrees with the MPS route to
$2\times10^{-10}$ wherever both were run (T = 7, 9 and 10), and at T = 9 it agrees
with the values published by Begušić, Gray and Chan (Sci. Adv. 10,
eadk4321, 2024; data at [Zenodo](https://doi.org/10.5281/zenodo.10223349))
to $1.8\times10^{-5}$ across the 17 angles. The source of that difference is unresolved. At T = 10 the two central angles,
$7\pi/32$ and $\pi/4$, were also contracted with the h = 2 split (10 terms,
24 core-hours per angle), which agrees with h = 3 to $2\times10^{-15}$.
T = 11 would need about $10^{17.5}$
operations per angle, some $4\times10^5$ times the T = 10 cost, and was not
attempted. The whole ladder is in `results/exact_reference_q62.csv`, and
`python src/exact_dataset.py score my_results.csv` scores any method
against it.

The capped sweeps discard coefficients of magnitude at most $10^{-10}$
before enforcing the term cap. An unbounded cap alone leaves that cutoff
in place. At T = 5 the total discarded mass exceeds two at 147 of 240
interior cap–angle points, including at least one for every cap.

Separately, the depth to which a capped Pauli run agrees with a $10^6$-term
run of the same method rises from 4 to 8 across 14 non-censored caps
(log-linear fit $R^2=0.81$; a power law fits comparably). Against the exact
values, that consistency depth is right where it is 4 or 6 (twelve caps up
to $1.5\times10^5$) and too large for the three biggest caps: 8 against a
validated depth of 6 for $2\times10^5$ and $3.5\times10^5$, and at least 20
against 8 for $5\times10^5$. The $10^6$-term run itself misses the tolerance
at T = 8 (0.022 at $\theta_h=\pi/4$, where the error grows with the cap from
$10^5$ to $10^6$), meets it again at T = 9, and misses it at T = 10 (0.030
at $\theta_h=7\pi/32$, where the caps $2\times10^5$ to $5\times10^5$ pass),
so its validated depth is 7. No cap is within 2% at every depth through
T = 10. `src/exact_comparison.py` prints the full table.

For comparison we ran Begušić's public sparse Pauli dynamics code, which
truncates by a coefficient threshold $\delta$ after absorbing the Clifford
part of each rotation, on the same machine. Maximum error over the 17
angles (final operator count is the largest over all runs):

| Setting | Operators | T=5 | T=6 | T=7 | T=8 | T=9 | T=10 | Core-hours |
|---|---|---|---|---|---|---|---|---|
| $\delta=10^{-3}$ | $1.3\times10^5$ | 0.019 | 0.017 | **0.059** | **0.034** | **0.102** | **0.104** | 0.10 |
| $\delta=3\times10^{-4}$ | $1.0\times10^6$ | 0.0071 | 0.0073 | **0.021** | 0.016 | **0.056** | **0.029** | 0.47 |
| $\delta=10^{-4}$ | $1.1\times10^7$ | 0.0025 | 0.0038 | 0.0074 | 0.019 | 0.016 | **0.027** | 3.4 |
| $\delta=3\times10^{-5}$ | $8.3\times10^7$ | 0.0005 | 0.0016 | 0.0042 | 0.0088 | 0.012 | **0.037** | 44 |
| top $B=10^6$ (this repo) | $10^6$ | 0.0029 | 0.0043 | 0.012 | **0.022** | 0.0088 | **0.030** | 1.4 |

Bold exceeds 2%. At $\delta=10^{-4}$ that code is within 2% at every depth
through T = 9 for about the cost of the $10^6$-term cap here, which is not;
through that depth it is the better choice for accuracy on this circuit. At
T = 10 it is outside 2% at every threshold, and the tightest threshold is
further off than the two before it: at $\theta_h=7\pi/32$ the estimate
passes the exact value (0.5459) and keeps falling, to 0.5085 at
$\delta=3\times10^{-5}$, just as the caps do at that angle. The exact
values at the two central angles were recomputed with different contraction
orders and agree to $10^{-15}$. At a matched operator count
($\delta=3\times10^{-4}$) its errors are larger than the cap's at four of
six depths. Its error is not monotone in depth either. Timings were
taken on a shared machine and are good to about a factor of two.

A tensor-network state does better than either Pauli truncation here.
`src/bp_tn.py` keeps one tensor per qubit, truncates each bond to $\chi$
values by simple update, and measures with a belief-propagation environment.
[Tindall et al.](https://arxiv.org/pdf/2306.14887#page=11)
also regauge the state with BP after every step. Here the BP messages
are used only at readout. The table reports maximum errors over the angle grid.

| $\chi$ | T=5 | T=6 | T=7 | T=8 | T=9 | T=10 | Core-hours |
|---|---|---|---|---|---|---|---|
| 16 | <1e-10 | 0.020 | **0.022** | **0.049** | **0.087** | **0.094** | 0.03 |
| 32 | <1e-10 | <1e-10 | 0.0085 | 0.013 | **0.031** | **0.042** | 0.24 |
| 64 | <1e-10 | <1e-10 | 2e-5 | 0.0047 | 0.0094 | 0.016 | 2.4 |
| 128 | – | – | – | 8e-5 | 0.0020 | 0.0052 | 15 |

At $\chi=64$ it is within 2% at every depth through T = 10, which no cap
and no threshold above is, and its error falls each time $\chi$ doubles.
While the bonds are untruncated ($2^{T-1}\le\chi$) the only error is the
tree approximation of the environment, which is below $10^{-10}$ through
T = 6, $2\times10^{-5}$ at T = 7 and $8\times10^{-5}$ at T = 8. The
$\chi=128$ row covers the 15 interior angles, measured from T = 8.
Run with no truncation on the backward light cone of the qubit
(`--lightcone --chis 0`), the network is within $7\times10^{-5}$ of the
exact values at T = 9 and within $2\times10^{-4}$ at T = 10 (seven central
angles), so its error there is almost all truncation.

### Two other single-site observables

The same test through T = 9 on $\langle Z_{53}\rangle$ (a two-neighbour
qubit) and $\langle Z_{26}\rangle$ (a three-neighbour qubit in the second
row), with exact values from `src/tn_exact.py --qubit`. Maximum error over
the 17 angles; the network rows are light-cone runs:

| Qubit | Method | T=5 | T=6 | T=7 | T=8 | T=9 |
|---|---|---|---|---|---|---|
| 62 | cap 1e5 | 0.0030 | 0.0085 | **0.037** | 0.019 | **0.063** |
| 62 | cap 1e6 | 0.0029 | 0.0043 | 0.012 | **0.022** | 0.0088 |
| 62 | threshold 1e-4 | 0.0025 | 0.0038 | 0.0074 | 0.019 | 0.016 |
| 62 | network, chi=64 | <1e-10 | <1e-10 | 2e-5 | 0.017 | 0.0056 |
| 53 | cap 1e5 | 0.0063 | 0.0069 | 0.014 | **0.041** | **0.029** |
| 53 | cap 1e6 | 0.0013 | 0.0070 | 0.0052 | 0.011 | **0.021** |
| 53 | threshold 1e-4 | 0.0014 | 0.0062 | 0.0058 | 0.017 | 0.014 |
| 53 | network, chi=64 | <1e-10 | <1e-10 | 1e-4 | 0.012 | 0.0026 |
| 26 | cap 1e5 | 0.0041 | 0.011 | **0.042** | 0.019 | **0.086** |
| 26 | cap 1e6 | 0.0029 | 0.0041 | 0.014 | **0.027** | **0.020** |
| 26 | threshold 1e-4 | 0.0025 | 0.0045 | 0.0072 | **0.025** | **0.024** |
| 26 | network, chi=64 | <1e-10 | <1e-10 | 5e-5 | 0.017 | 0.0037 |

The depth a Pauli budget can be trusted to changes with the qubit, and the
threshold code, inside 2% through T = 9 on qubits 62 and 53, is outside it
on qubit 26 at T = 8 and 9. The network is inside 2% on all three at
$\chi=32$, 64 and 128. Its truncation error is irregular near
$15\pi/32$: at $\chi=64$ the T = 8 error is three to five times the T = 9
error, and on qubit 62 at T = 10 the light-cone run at $\chi=128$ (0.014)
is worse than at $\chi=64$ (0.0071). Changing the gate order alone does not remove this irregularity at
$\chi=64$, $T=8$. At the same depth and $15\pi/32$, reversing the RZZ
gate order at $\chi=32$ reduces the error from 0.0142 to 0.0028. In a
targeted study of 24 settings, the range across forward, reversed and
alternating gate schedules exceeded 0.001 in ten cases. Reversing only
the BP message order shifted no estimate by more than $10^{-12}$.

### A two-site test

For the nearest-neighbour product $\langle Z_{62} Z_{63}\rangle$ we
contracted the double layer directly at all 17 angles for $T=5$ to $8$.
A separate three-step Pauli expansion with an MPS for the remaining steps
agrees within $10^{-10}$ at all 34 points at $T=5,6$. The following
values are maximum absolute errors over the 17 angles.

| Method | T=5 | T=6 | T=7 | T=8 |
|---|---:|---:|---:|---:|
| Cap 2,000 | **0.0226** | **0.0270** | **0.0744** | **0.0257** |
| Cap 10,000 | 0.0109 | 0.0076 | **0.0452** | **0.0268** |
| Cap 50,000 | 0.0080 | 0.0137 | **0.0319** | **0.0365** |
| Cap 100,000 | 0.0050 | 0.0163 | **0.0240** | **0.0339** |
| Light-cone BP, χ=32 | <1e-10 | <1e-10 | 0.0023 | 0.0041 |
| Light-cone BP, χ=64 | <1e-10 | <1e-10 | 0.00002 | 0.00058 |

### Does a convergence test catch the failures?

Usually there is no exact value, and a run is trusted when a second run with
more resources agrees with it. Graded against the exact values on
$\langle Z_{62}\rangle$ at T = 5 to 10 (all pairs of the 16 Pauli caps,
agreement within 0.02 at every interior angle):

| Ratio of caps | Pairs | Larger cap outside 2% | Agree | Agree, but the larger cap is outside 2% |
|---|---|---|---|---|
| 1-2 | 84 | 55 | 82 | 53 |
| 2-5 | 186 | 114 | 116 | 64 |
| 5-10 | 114 | 63 | 41 | 17 |
| 10-50 | 210 | 92 | 48 | 11 |
| 50-500 | 126 | 40 | 19 | 0 |

Below a factor of two, the runs that agree are wrong as often as all the runs
(65%), so agreement adds little in this sample.
All 19 agreements at ratios of 50 or more occur at T=6, where every larger
run in that group passes. At T=9, pooling all ratios, 28 of the 29 accepted
pairs are wrong. These counts reuse runs across pairs.

A run's own lost operator norm gives a stricter rule. "Accept a result if at
most 1% of the squared norm is lost" was chosen on qubit 62; on qubits 53 and
26, where it was not fitted, it accepted 104 of 251 truncated single-angle
results and none of them was outside 2%. It also rejected 132 that were fine,
and as a test of a whole angle grid it accepts almost nothing (1 of 96 runs on
qubit 62). Neither rule is better in every use: when both accept the same
number of single-angle results (caps a factor of 5 to 10 apart), the lost norm
admits fewer failures at 505 acceptances (0 against 2) and more at 1305 (160
against 84). At a tolerance of 1% the same limit admits 18 failures in 409.

### Stopping at the first agreement

We replayed the stored sweeps at each of the six depths from T=5 to 10
on qubit 62. We stop when the last two or three runs span at most 0.02 at
every interior angle and grade the last run against the exact reference.
Each cell counts correct stops / incorrect stops / no stops.

| Increasing resource sequence | Two runs | Three runs |
|---|---|---|
| All 16 caps | 1 / 5 / 0 | 1 / 5 / 0 |
| All caps starting at 10,000 | 0 / 6 / 0 | 1 / 5 / 0 |
| All caps starting at 100,000 | 3 / 3 / 0 | 3 / 2 / 1 |
| 100k, 200k, 500k, 1M | 3 / 3 / 0 | 4 / 0 / 2 |
| 10k, 50k, 200k, 1M | 3 / 2 / 1 | 2 / 0 / 4 |
| 10k, 100k, 1M | 2 / 0 / 4 | 0 / 0 / 6 |
| Decreasing coefficient thresholds | 4 / 1 / 1 | 3 / 0 / 3 |
| Full BP, doubling χ from 16 to 64 and to 128 where available | 6 / 0 / 0 | 3 / 0 / 3 |

The higher starting caps are exploratory. Keeping all subsequent caps
and varying the start across the 14 possible three-run sequences gives
zero to six wrong stops. The tenfold schedule has just one three-run window.
Replaying the four coefficient thresholds independently at the 90 interior
angle–depth points gives 86 / 3 / 1 for two runs and 81 / 0 / 9 for three.
The replay ends at the last threshold and imposes no time limit.

Using light-cone BP at χ=64 as the comparison for each Pauli grid, agreement
within 0.02 accepted all 47 accurate grids and rejected all 69 inaccurate
ones on the three single sites. Separately it accepted six and rejected ten
correctly on the pair. BP itself passed throughout. The comparisons reuse
16 distinct single-site BP grids. The agreement rule can fail for individual angles or other
tolerances. The figure uses matched populations on qubit 62, excluding the
smallest cap because it has no predecessor. Points mark the stated gap and
lost-norm limits. The dotted lines show the unscreened failure fractions.

![Fraction wrong among accepted results versus coverage](results/figures/coverage.png)

As an exploratory check, we repeated the comparison on the full lattice
at all 96 cap–depth grids of qubit 62. Each row reuses six BP grids.
Both methods can fail the grid at different angles.

| χ | Both outside tolerance | Accepted | Wrong among accepted | Accurate grids rejected |
|---|---:|---:|---:|---:|
| 16 | 52 | 13 | 0 | 21 |
| 32 | 28 | 23 | 0 | 11 |
| 64 | 0 | 34 | 0 | 0 |

### Twenty steps

We found no public exact grid at T = 20 and compare five published estimates. The
caps $5\times10^5$ and $10^6$ agree with each other to 0.009 on the whole
grid, yet at $7\pi/32$ they give 0.230 and 0.234 where five published
tensor-network and sparse Pauli results lie between 0.509 and 0.537. At that
angle the $10^6$ cap had already lost 14.5% of the squared norm by T = 10.
The tensor-network state at $\chi=64$, inside 2% through T = 10, is up to
0.12 above the five comparison curves at T = 20. At $\chi=128$, run at the nine
angles $4\pi/32$ to $12\pi/32$, it is inside the published range up to
$7\pi/32$ and still up to 0.07 above it from $8\pi/32$ on. At $12\pi/32$ the
runs at $\chi=32$ and 64 agree (0.081 and 0.083), and $\chi=128$ gives 0.042.

The discarded Pauli coefficient mass is a rigorous upper bound on the
error (each truncation removes an operator whose norm is at most its
coefficient mass, and the remaining unitary layers preserve operator norm).
It is very loose: against the exact values it overestimates the error by a
median factor above $10^4$ and certifies the 2% tolerance only through
T = 4. The squared operator norm lost to truncation is more useful: over 1270
truncated (cap, angle, depth) points at T = 5 to 10, no result that lost at
most 1% was outside the tolerance, but the rule rejects 673 of the 1082 that
were inside, and the limit was chosen after the fact (the first failure sits
at a loss of 1.1%). Above that limit the size of the loss does not rank the
errors at T = 9 and 10 (Spearman 0.07 and 0.01).
See `src/error_bound.py` and `src/mechanism.py`. The older
chi=64-vs-chi=32 criterion printed by `src/analysis.py` as `T*` gives 4;
`src/workstation_boundary.py` shows that gap is driven by the chi=32 tier.
The full writeup is kept as a local manuscript draft (not part of this
public repo).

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
- `src/budget_sweep.py` — extra sparse-Pauli-propagation term-cap tiers
  (5e3, 1e4, 5e4, 2e5, 1e6) beyond `sweep.py`'s coarse grid, for the
  resource-scaling curve in the report. Produces
  `results/pauli_prop_budgets_q62.json`.
- `src/budget_sweep_2.py` — a second, denser round of term-cap tiers (2e3
  to 3.5e5, all below the ~B^3 cost cliff discovered between 500k and 1M)
  to strengthen the T_c(B) fit from 6 to 14 non-censored points. Produces
  `results/pauli_prop_budgets2_q62.json`.
- `src/mechanism.py` — tests whether T_c(B) is explained by a measurable
  quantity rather than being a bare fit: falsifies the naive
  "raw-term-count-crosses-B" hypothesis, checks the inequality
  `err(T,B) <= dropped_mass(T,B) + dropped_mass(T,ref)` (a rigorous bound,
  see `src/error_bound.py`), and fits the empirical error-vs-dropped-mass
  relationship (both pooled and per-T).
- `src/ground_truth_check.py` — targeted BlueQubit `mps.gpu` chi=512 runs
  at the specific (theta, T) points that determine the T_c=6/T_c=8
  crossings, as an independent (non-self-consistency) accuracy reference.
  Hard cost cap; requires `BLUEQUBIT_API_TOKEN`. Produces
  `results/ground_truth_chi512_q62.json`.
- `src/local_chi_convergence.py` — local Aer MPS at high bond dimension
  (chi=512..4096 at T=5 on all 17 angles; chi=512/1024 spot checks at T=6).
  Produces `results/local_mps_T{5,6}_convergence_q62.json`.
- `src/hybrid_exact.py` — numerically exact reference through T=8 (and at
  a few small angles at T=9 and 10, as a check on `tn_exact.py`) from a
  Heisenberg/Schroedinger split: untruncated Pauli expansion of the last h
  steps, untruncated MPS for the first s steps, contracted with a
  prefix-sharing evaluator. Run as
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/hybrid_exact.py T [--splits h1,h2] [--angles i,j]`
  (single-threaded BLAS avoids thread thrashing on the many small matrix
  products). Produces `results/hybrid_exact_T{T}_q62.json`; resumable.
- `src/tn_exact.py` — exact reference at T=9 and T=10 from the same split
  with h=3, each of the 48 terms contracted exactly as a tensor network
  (cotengra; contraction orders are searched once per term, cached in
  `results/tn_work/`, and reused at every angle; contractions wider than
  $2^{27}$ are sliced). Needs packages that are not in
  `requirements.txt`: `pip install cotengra cotengrust kahypar autoray`
  (a separate venv is advisable; cotengra needs a recent autoray). Run as
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/tn_exact.py T --h 3 [--angles i,j] [--workers N] [--repeats R] [--rehearse]`;
  `--rehearse` only searches orders and reports the cost. Produces
  `results/tn_exact_T{T}_q62.json`.
- `src/exact_dataset.py` — builds `results/exact_reference_q62.csv`, the
  exact reference ladder for <Z_62> on the 17-angle grid (T=1-4 untruncated
  Pauli expansion, T=5-8 split picture with an MPS, T=9-10 split picture
  with tensor-network contraction; Begušić, Gray & Chan's published T=9
  values are kept in `results/external/` as a check), and scores any method against it:
  `python src/exact_dataset.py score my_results.csv` with columns
  `T,theta_h,expval` prints the maximum error per depth and the validated
  depth.
- `src/error_bound.py` — checks the discarded-mass bound against the exact
  ladder and measures how loose it is; also evaluates the retained operator
  norm as a diagnostic (needs `src/norm_sweep.py`).
- `src/norm_sweep.py` — reruns the Pauli caps to T=10 recording the retained
  operator norm. Produces `results/pauli_norm_T10_q62.json`.
- `src/external_methods.py` — scores the T=9 results that Begušić, Gray &
  Chan published for four methods (SPD, PEPS, PEPO, MIX; copied unchanged to
  `results/external/`) next to this repository's tiers. Their maximum errors
  are 0.0008-0.0042; the $10^6$-term cap here is at 0.0088 and every smaller
  cap is outside 2%.
  It also scores `results/spd_external_q62.json` at T=5-10 when present.
- `src/bp_tn.py` — a tensor-network state with one tensor per qubit, bonds
  truncated to `chi` by simple update, and expectation values from a
  belief-propagation environment at readout only. Writes `results/bp_tn_q62.json`; `src/external_methods.py`
  scores it when present. With `--lightcone --qubit q` it evolves only the
  backward light cone of qubit `q` (`--chis 0` for no truncation) and writes
  `results/bp_tn_cone_q{q}.json`.
- `src/qubit_study.py` — repeats the test on another single-site observable:
  `run` does the capped Pauli propagation, `score` compares it, the
  threshold code and the tensor network with exact values from
  `src/tn_exact.py --qubit q`.
- `src/convergence_tests.py` — counts how often agreement between two runs of
  one method gives the right verdict, and tests the lost-norm rule on qubits
  53 and 26.
- `src/schematic.py` — draws the summary figure (`results/figures/schematic.pdf`):
  the exact split, what a convergence test can miss, and the three method
  families at T = 10, $7\pi/32$.
- `src/twenty_steps.py` — compares the Pauli caps and the tensor network at
  T = 20 with published values. Those of Begušić, Gray & Chan are in
  `results/external/`. Those of Tindall et al. are not included, because
  their repository states no licence: download `Z62TrotterSteps20BPTNS.npz`
  from [JoeyT1994/BP-TNS-Data](https://github.com/JoeyT1994/BP-TNS-Data)
  into `results/external/`. The script skips those columns without it.
- `src/spd_external.py` — runs Begušić's public sparse Pauli dynamics code
  (github.com/tbegusic/spd, GPL-3.0, not included here; pass a clone with
  `--spd-path`) on this circuit at chosen coefficient thresholds and writes
  `results/spd_external_q62.json`.
- `src/exact_comparison.py` — compares every Pauli cap and MPS tier with
  the exact reference and prints the exact-referenced validated depth of
  each cap.
- `src/workstation_boundary.py` — the cross-method comparison (MPS chi=64
  vs. Pauli B=1e5) and the T=5 comparison against the converged MPS
  reference (which the exact reference reproduces to 1e-10).
- `src/bq_point.py` — single BlueQubit MPS point (used for the T=6
  chi=1024/2048 `mps.cpu` runs in `results/bq/`).
- `src/chi128_bluequbit_sweep.py` — the chi=128 MPS tier for the same
  resource-scaling curve, run on BlueQubit's `mps.gpu` device rather than
  local Aer (local Aer's per-point runtime was growing too fast with chi
  to cover the full angle sweep at this tier in reasonable time). T-ordered
  (cheapest first) with a hard cost cap so a bad estimate can't run away;
  requires `pip install bluequbit` and `BLUEQUBIT_API_TOKEN` in the
  environment (never written to a file). Produces
  `results/mps_chi128_bluequbit_q62.json`. Stops at T=10: T=12's
  114-qubit light cone exceeds BlueQubit's 98-qubit MPS limit.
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
  full theta_h grid), plus the resource-scaling curve
  (`resource_scaling_curve`, `fit_log_scaling`, `fit_power_law`,
  `compare_log_vs_power_law`, `bootstrap_scaling_fit`,
  `epsilon_sensitivity`): T_c at every resource tier compared against its
  method's best-available reference tier, a T_c ~ a*ln(B) + b fit over the
  non-right-censored points, an AICc comparison against a power-law
  alternative, bootstrap confidence intervals (resampling theta_h), and a
  sensitivity check across tolerance values.
- `src/make_plots.py` — generates the report's figures (Times New Roman,
  panel-lettered, no in-plot titles — captions carry that in the manuscript).
- `notebooks/generate_figures.ipynb` — interactive wrapper around
  `src/make_plots.py`: builds the consolidated tables, calls each `fig_*`
  function, and displays the resulting PNG inline per cell. Reuses the
  plotting functions rather than duplicating them, so it can't drift from
  the script; run it after any change to `results/*.json` or to
  `make_plots.py` to regenerate and preview every figure.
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
  stabilizer-vs-exact at the Clifford points. Run with `pytest tests/`.
- `results/` — sweep output (JSON) and figures (`results/figures/`).
- `report/` — manuscript draft and report source. Kept local-only
  (gitignored, not pushed to this public repo).

## Reproducing

For the new analyses from saved data, run `python3 src/stopping.py`.
It generates `results/stopping.json` (including the first decisions,
all feasible dense starts in `starting_caps`, individual threshold decisions
in `threshold_by_angle`, the full-lattice control in `full_lattice_cross`,
per-depth counts by cap ratio, individual cross-method comparisons and
gate-order spreads) and `results/figures/coverage.{pdf,png}`.

To recompute the additional simulations, run the following commands.
They resume by default. Add `--fresh` to recompute a finished experiment.
The exact calculation uses the optional cotengra environment described
above. Contraction searches may give different orders and roundoff errors.

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 src/extension_runs.py exact
python3 src/extension_runs.py pair --workers 4
python3 src/extension_runs.py order --workers 3
python3 src/stopping.py
```

The three `results/extension_*.json` files use job keys
`[method or order, cap or chi, T, k]`. Exact rows contain the full grid
in increasing k. Cap rows contain all depths from 0 through T. BP rows
are single estimates. The extensions postdate v1.0.0.

### Original sweeps

```
python3 -m pytest tests/                          # correctness checks
python3 src/sweep.py --method both                 # coarse theta x T x budget sweep (T up to 24)
python3 src/fine_sweep.py                            # dense T=1..10 MPS sweep
python3 src/fine_sweep_retry.py                        # backfill any crashed points (rerun until 0 missing)
python3 src/secondary_check.py                           # robustness check on other qubits
python3 src/budget_sweep.py                              # extra PP term-cap tiers for the scaling curve
python3 src/budget_sweep_2.py                              # denser round of PP term-cap tiers (2e3-3.5e5)
BLUEQUBIT_API_TOKEN=... python3 src/chi128_bluequbit_sweep.py  # chi=128 tier (costs ~$35 in BlueQubit credits)
BLUEQUBIT_API_TOKEN=... python3 src/ground_truth_check.py      # targeted chi=512 ground-truth points (costs ~$5-15)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 src/hybrid_exact.py 5 --splits 3,2   # exact reference, T=5 (seconds)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 src/hybrid_exact.py 6 --splits 4,3   # exact reference, T=6 (about a minute)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 src/hybrid_exact.py 7 --splits 4     # exact reference, T=7 (about 5 minutes)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 src/hybrid_exact.py 8 --splits 4     # exact reference, T=8 (72 core-hours; split the 17 angles across processes with --angles)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 src/tn_exact.py 9 --h 3 --workers 6    # exact reference, T=9 (3.5 core-hours; needs cotengra, see above)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 src/tn_exact.py 10 --h 3 --workers 6 --repeats 256   # exact reference, T=10 (about a day)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 src/bp_tn.py --chis 16,32,64 --tmin 5   # belief-propagation tensor network, T=5-10 (2.7 core-hours)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 src/bp_tn.py --chis 128 --angles 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --tmin 8 --workers 4   # chi=128 (15 core-hours, several GB per worker)
for q in 53 26; do                                           # the same test on two other qubits, T=5-9
  python3 src/qubit_study.py run --qubit $q
  for T in 5 6 7 8 9; do python3 src/tn_exact.py $T --h 3 --qubit $q --workers 5; done
  python3 src/bp_tn.py --lightcone --qubit $q --chis 0,32,64,128 --tmin 5 --tmax 9 --workers 3
  python3 src/qubit_study.py score --qubit $q
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 src/bp_tn.py --chis 32,64 --tmin 11 --tmax 20 --workers 4   # tensor network at T=20 (8.7 core-hours)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 src/bp_tn.py --chis 128 --angles 4,5,6,7,8,9,10,11,12 --tmin 11 --tmax 20 --workers 3   # chi=128 at T=20 (62 core-hours)
python3 src/convergence_tests.py                            # how often a convergence test is right
python3 src/twenty_steps.py                                 # T=20 against published values
python3 src/exact_dataset.py build                          # collect the exact ladder into one CSV
python3 src/exact_comparison.py                             # every tier vs. the exact reference
git clone https://github.com/tbegusic/spd /path/to/spd       # external code, GPL-3.0, kept outside this repo
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 src/spd_external.py --spd-path /path/to/spd --depths 5,6,7,8,9,10 --thresholds 1e-3,3e-4,1e-4,3e-5 --workers 4   # 3e-5 alone takes 44 core-hours
python3 src/external_methods.py                             # other groups' methods vs. the exact reference
python3 src/mechanism.py                                    # tests/verifies the dropped-mass mechanism
python3 src/analysis.py                                      # prints T*, the error table, and the T_c(B) scaling fit
python3 src/make_plots.py                                     # regenerates results/figures/*.png
```

Note: `requirements.txt`'s pinned versions (numpy 1.26.4, qiskit-aer 0.17.1)
predate Python 3.14 wheel support. If your `python3`/venv resolves to 3.14,
`pip install -r requirements.txt` will silently fail to install anything
importable — use a 3.10-3.12 interpreter instead (this repo's own
development environment was Anaconda's Python 3.10).

Note: Qiskit Aer's `matrix_product_state` backend proved unreliable under
high process concurrency in this qiskit-aer version (0.17.1) — it can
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

## How to cite

If you use this code or the exact reference values, please cite the archived
release:

```bibtex
@software{dosreis2026kickedising,
  author    = {dos Reis, Roberto},
  title     = {Exact reference values and truncated classical simulations of the
               127-qubit kicked-{Ising} circuit: code and data},
  year      = {2026},
  version   = {v1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25340684}
}
```

That DOI is for v1.0.0. [10.5281/zenodo.25340683](https://doi.org/10.5281/zenodo.25340683)
always points to the latest version. The published values in
`results/external/` come from Begušić, Gray and Chan, *Sci. Adv.* **10**,
eadk4321 (2024); please cite that paper if you use them.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Roberto Reis.
