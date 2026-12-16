"""Cross-validation of all three methods against each other on the real
127-qubit heavy-hex topology (not just small toy graphs) for T small enough
that exact light-cone-restricted statevector simulation is tractable. This
is the integration test that caught the Aer multi-snapshot bug documented
in mps_sim.py -- keep it as a regression guard.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from exact_sim import exact_expectation, stabilizer_expectation_full_device  # noqa: E402
from mps_sim import run_mps_sweep_T  # noqa: E402
from pauli_prop import TruncationBudget, run_pauli_propagation  # noqa: E402
from topology import heavy_hex_edges  # noqa: E402

EDGES = heavy_hex_edges()
EXACT_BUDGET = TruncationBudget(max_terms=10**7, coeff_threshold=0.0)


@pytest.mark.parametrize("theta_h", [0.1, np.pi / 8, np.pi / 4, np.pi / 3])
def test_three_methods_agree_on_real_topology(theta_h):
    T = 4
    obs_qubit = 62

    exact = exact_expectation(EDGES, theta_h, T, obs_qubit)["expval"]
    pp = run_pauli_propagation(EDGES, theta_h, T, obs_qubit, EXACT_BUDGET)["expval"]
    mps = run_mps_sweep_T(EDGES, 127, theta_h, list(range(1, T + 1)), obs_qubit, chi=64)["expval"]

    np.testing.assert_allclose(pp, exact, atol=1e-6)
    np.testing.assert_allclose(mps, exact[1:], atol=1e-6)


@pytest.mark.parametrize("theta_h", [0.0, np.pi / 2])
def test_stabilizer_matches_exact_lightcone_at_clifford_points(theta_h):
    """RX(0)=I and RX(pi/2) are both Clifford (RZZ(theta_J) already is), so
    the full-device stabilizer shortcut must agree with the independent
    light-cone-restricted exact statevector method for T small enough that
    the latter is tractable. Capped at T=4 (19-qubit lightcone, <10MB
    statevector) deliberately -- T=5 already needs a 31-qubit/~34GB
    statevector via Statevector.evolve, which is not just slow but pushes
    this machine into swap and can run for hours; that's the exact
    tractability cliff exact_sim.py's docstring warns about, hit for real
    once during this project (see README caveats)."""
    for T in [1, 2, 3, 4]:
        exact = exact_expectation(EDGES, theta_h, T, 62)["expval"][T]
        stab = stabilizer_expectation_full_device(EDGES, theta_h, T, 62)
        assert stab == pytest.approx(exact, abs=1e-8)


def test_exact_ladder_is_complete_and_matches_published_T9():
    """The released ladder covers T = 1..10 on all 17 angles, and its T = 9
    values (computed here by tensor-network contraction) agree with those
    published by Begusic, Gray and Chan to their single-precision accuracy."""
    import exact_dataset

    ladder = exact_dataset.load()
    assert sorted(ladder) == list(range(1, 11))
    for T, values in ladder.items():
        assert len(values) == 17 and None not in values
        assert abs(values[0] - 1.0) < 1e-12 and abs(values[16]) < 1e-12
    published = exact_dataset.published_T9()
    assert max(abs(a - b) for a, b in zip(ladder[9], published)) < 5e-5


def test_bp_tensor_network_is_exact_before_truncation():
    """The belief-propagation tensor network of bp_tn.py reproduces the exact
    ladder while its bonds are untruncated (bond dimension 2**(T-1) <= chi)."""
    import exact_dataset
    from bp_tn import run

    ladder = exact_dataset.load()
    for rec in run((8, 8, 4, 1)):
        assert rec["expval"] == pytest.approx(ladder[rec["T"]][8], abs=1e-9)


@pytest.mark.parametrize("qubit", [53, 26])
def test_other_qubits_exact_values_match_untruncated_tensor_network(qubit):
    """The exact Z_53 and Z_26 values stored by tn_exact.py agree at T=5 with an
    untruncated light-cone tensor network, which is a separate calculation and
    has no loop error at that depth."""
    import json
    from pathlib import Path
    from bp_tn import run_cone

    path = Path(__file__).resolve().parents[1] / "results" / f"tn_exact_T5_q{qubit}.json"
    exact = {r["k"]: r["expval"] for r in json.loads(path.read_text())}
    for k in (5, 8, 11):
        rec = run_cone((k, 0, 5, qubit))[-1]
        assert rec["T"] == 5 and rec["expval"] == pytest.approx(exact[k], abs=1e-9)
