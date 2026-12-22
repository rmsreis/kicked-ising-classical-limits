"""Regression checks for the stopping analysis and nearest-neighbour measurements."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest
from qiskit.quantum_info import Pauli, Statevector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import stopping as st
from bp_tn import run_cone
from circuit import build_trotter_circuit
from extension_runs import direct_zz, PAIR, edges
from hybrid_exact import hybrid_expectation
from pauli_prop import TruncationBudget, run_pauli_propagation


def test_first_stop_checks_outer_pair_and_stops_before_last_run():
    values = [[0, 0], [0.015, 0], [0.030, 0], [0.031, 0], [1, 1]]
    assert st.first_stop(values, 2)[0] == 1
    assert st.first_stop(values, 3)[0] == 3
    assert st.first_stop(values[:3], 3) is None
    assert st.first_stop([[0], [0.02]], 2) == (1, 0.02)


def test_coverage_ties_are_indivisible():
    x, y = st.risk_curve(np.array([1, 2, 1, 3]), np.array([0, 0, 1, 1]))
    np.testing.assert_allclose(x, [0.5, 0.75, 1])
    np.testing.assert_allclose(y, [0.5, 1 / 3, 0.5])


def test_ratio_margins_and_large_ratio_selection():
    ref, families = st.exact(62), st.runs(62)
    data = st.stratify(families["cap"], ref)
    for lo, expected in zip(
        (1, 2, 5, 10, 50),
        [(84, 55, 82, 53), (186, 114, 116, 64), (114, 63, 41, 17), (210, 92, 48, 11), (126, 40, 19, 0)],
    ):
        assert (
            tuple(
                sum(r[key] for r in data if r["ratio_min"] == lo)
                for key in ("pairs", "outside", "accepted", "false")
            )
            == expected
        )
    assert [(r["T"], r["distinct_accepted"]) for r in data if r["ratio_min"] == 50 and r["accepted"]] == [
        (6, 6)
    ]
    for width in (2, 3):
        rows = [
            r for r in st.stopping_tables(families, ref) if r["schedule"] == "dense" and r["width"] == width
        ]
        assert [r["T"] for r in rows if r["outcome"] == "wrong"] == [5, 7, 8, 9, 10]


def test_bp_screen_single_site():
    data = [
        r
        for q in (62, 53, 26)
        for r in st.cross_method(str(q), st.runs(q), st.exact(q), range(5, 11 if q == 62 else 10), [64])
    ]
    assert len(data) == 116
    assert sum(r["gap"] <= 0.02 for r in data) == 47
    assert all((r["gap"] <= 0.02) == (r["error"] <= 0.02) for r in data)


def test_pair_across_word_boundary_vs_statevector():
    # Local indices 0,1,2 correspond to 63,64,65 on a three-site chain.
    graph = [(63, 64), (64, 65)]
    theta = 7 * math.pi / 32
    state = Statevector.from_instruction(build_trotter_circuit([(0, 1), (1, 2)], 3, theta, 4))
    expected = state.expectation_value(Pauli("IZZ")).real
    pp = run_pauli_propagation(graph, theta, 4, (63, 64), TruncationBudget(10000, 0))
    assert pp["expval"][-1] == pytest.approx(expected, abs=1e-11)
    for order in ("forward", "reverse", "alternating"):
        (rec,) = run_cone((7, 8, 4, (63, 64)), gate_order=order, edges=graph)
        assert rec["expval"] == pytest.approx(expected, abs=1e-10)
    pytest.importorskip("cotengra")
    assert direct_zz(4, [7], (63, 64), graph)[0] == pytest.approx(expected, abs=1e-11)


@pytest.mark.parametrize("t", (5, 6))
def test_pair_direct_contraction_vs_split(t):
    ref = next(r["expval"] for r in st.extension("exact") if r["job"][2] == t)
    for k, v in enumerate(ref):
        check = hybrid_expectation(edges(), k * math.pi / 32, 3, t - 3, PAIR)
        assert not check["bond_limit_reached"]
        assert abs(check["expval"] - v) < 1e-9


def test_order_control_and_pair_coverage():
    data = st.order_study(st.exact(62))
    assert len(data) == 24 and max(r["bp_shift"] for r in data) < 1e-8
    errors, screen, comparisons = st.pair_study()
    assert len(comparisons) == 32 and len(errors) == 6
    assert max(errors["network, light cone 64"][:2]) < 1e-9
    assert sum(screen.values()) == 217 and screen["false_accept"] == 0
    assert all((r["gap"] <= 0.02) == (r["error"] <= 0.02) for r in comparisons)
    assert sum(r["spread"] > 0.001 for r in data) == 10


def test_coverage_uses_the_same_predecessor_and_target():
    grids, angles = st.coverage_data()
    assert grids.shape == (4, 90)
    assert angles.shape == (4, 1186)
    assert st.classify(grids[0], grids[3])["false_accept"] == 55
    assert st.classify(grids[2], grids[3])["false_accept"] == 0
    assert st.classify(angles[2], angles[3])["false_accept"] == 2


def test_first_decisions_by_starting_cap_and_angle():
    fam, ref = st.runs(62), st.exact(62)
    starts = st.starting_caps(fam["cap"], ref)
    assert len(starts) == (15 + 14) * 6
    stops = st.stopping_tables(fam, ref)
    angles = list(st.replay(sorted(fam["threshold"].items()), ref, family="threshold", by_angle=True))

    def outcomes(rows, width):
        return tuple(
            sum(r["width"] == width and r["outcome"] == name for r in rows)
            for name in ("correct", "wrong", "no stop")
        )

    assert outcomes([r for r in starts if r["start"] == 100000], 3) == (3, 2, 1)
    assert outcomes([r for r in stops if r["schedule"] == "coarse_100k"], 3) == (4, 0, 2)
    assert outcomes(angles, 2) == (86, 3, 1)
    assert outcomes(angles, 3) == (81, 0, 9)
    assert len({(r["width"], r["T"], r["k"]) for r in angles}) == 180


def test_full_lattice_screen_when_both_methods_fail():
    rows = st.cross_method("Z62", st.runs(62), st.exact(62), st.DEPTHS, [16, 32, 64], network="network, full")
    for chi, both, accepted, missed in [(16, 52, 13, 21), (32, 28, 23, 11), (64, 0, 34, 0)]:
        sample = [r for r in rows if r["chi"] == chi]
        assert len(sample) == 96
        assert sum(min(r["error"], r["bp_error"]) > st.EPS for r in sample) == both
        counts = st.classify([r["gap"] for r in sample], [r["error"] for r in sample])
        assert counts == dict(correct_accept=accepted, false_accept=0, correct_reject=62, false_reject=missed)
