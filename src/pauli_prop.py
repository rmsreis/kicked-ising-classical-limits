"""Sparse Pauli propagation (Heisenberg-picture operator backpropagation)
for the kicked-Ising Floquet circuit, built from scratch.

Each Pauli string is stored in symplectic form as a bit pair (x,z) per
qubit (I=(0,0), X=(1,0), Z=(0,1), Y=(1,1)), packed into two 128-bit masks
(xmask, zmask), each split into a lo/hi pair of uint64 words since 127
qubits doesn't fit in one 64-bit word. Coefficients stay real-valued: both
gates used here (RZZ at the Clifford point, and RX at any angle) only ever
introduce +-1 signs or real cos/sin factors when conjugating a Hermitian
Pauli string, never complex phases.

Conjugation rules below were derived numerically from Qiskit's exact gate
matrices (see notes in README/report) rather than by hand, and are
independently re-checked against Qiskit in tests/test_pauli_prop.py.

  RX(theta) conjugation (single qubit, any theta):
    I -> I,  X -> X   (unchanged)
    Z -> cos(theta) Z + sin(theta) Y
    Y -> cos(theta) Y - sin(theta) Z

  RZZ(theta_J = -pi/2) conjugation (Clifford; symmetric under swapping the
  two qubits, so applies regardless of which edge endpoint is "first"):
    II->II  IX->ZY  IY->-ZX  IZ->IZ
    XI->YZ  XX->XX  XY->XY   XZ->YI
    YI->-XZ YX->YX  YY->YY   YZ->-XI
    ZI->ZI  ZX->IY  ZY->-IX  ZZ->ZZ
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

N_QUBITS = 127

_LABEL_TO_XZ = {"I": (0, 0), "X": (1, 0), "Z": (0, 1), "Y": (1, 1)}

_RZZ_TABLE_LABELS = {
    ("I", "I"): ("I", "I", 1), ("I", "X"): ("Z", "Y", 1),
    ("I", "Y"): ("Z", "X", -1), ("I", "Z"): ("I", "Z", 1),
    ("X", "I"): ("Y", "Z", 1), ("X", "X"): ("X", "X", 1),
    ("X", "Y"): ("X", "Y", 1), ("X", "Z"): ("Y", "I", 1),
    ("Y", "I"): ("X", "Z", -1), ("Y", "X"): ("Y", "X", 1),
    ("Y", "Y"): ("Y", "Y", 1), ("Y", "Z"): ("X", "I", -1),
    ("Z", "I"): ("Z", "I", 1), ("Z", "X"): ("I", "Y", 1),
    ("Z", "Y"): ("I", "X", -1), ("Z", "Z"): ("Z", "Z", 1),
}

# Build flat lookup arrays indexed by xa*8 + za*4 + xb*2 + zb.
_RZZ_OUT_XA = np.zeros(16, dtype=np.uint64)
_RZZ_OUT_ZA = np.zeros(16, dtype=np.uint64)
_RZZ_OUT_XB = np.zeros(16, dtype=np.uint64)
_RZZ_OUT_ZB = np.zeros(16, dtype=np.uint64)
_RZZ_OUT_SIGN = np.zeros(16, dtype=np.float64)
for (la, lb), (loa, lob, sign) in _RZZ_TABLE_LABELS.items():
    xa, za = _LABEL_TO_XZ[la]
    xb, zb = _LABEL_TO_XZ[lb]
    idx = xa * 8 + za * 4 + xb * 2 + zb
    oxa, oza = _LABEL_TO_XZ[loa]
    oxb, ozb = _LABEL_TO_XZ[lob]
    _RZZ_OUT_XA[idx] = oxa
    _RZZ_OUT_ZA[idx] = oza
    _RZZ_OUT_XB[idx] = oxb
    _RZZ_OUT_ZB[idx] = ozb
    _RZZ_OUT_SIGN[idx] = sign


def _word_bit(q: int) -> tuple[str, int]:
    return ("lo", q) if q < 64 else ("hi", q - 64)


@dataclass
class TruncationBudget:
    max_terms: int
    coeff_threshold: float = 1e-10


@dataclass
class PauliState:
    xlo: np.ndarray
    xhi: np.ndarray
    zlo: np.ndarray
    zhi: np.ndarray
    coeff: np.ndarray

    def __len__(self) -> int:
        return len(self.coeff)

    @staticmethod
    def single_z(qubit: int, n_terms_hint: int = 1) -> "PauliState":
        return PauliState.z_product((qubit,))

    @staticmethod
    def z_product(sites: tuple[int, ...]) -> "PauliState":
        """One Pauli string with Z on each listed site."""
        if not sites or len(set(sites)) != len(sites) or any(not 0 <= q < N_QUBITS for q in sites):
            raise ValueError("Expected distinct sites in the 127-qubit device")
        zlo = np.zeros(1, dtype=np.uint64)
        zhi = np.zeros(1, dtype=np.uint64)
        for q in sites:
            word, bit = _word_bit(q)
            target = zlo if word == "lo" else zhi
            target[0] |= np.uint64(1) << np.uint64(bit)
        return PauliState(
            xlo=np.zeros(1, dtype=np.uint64),
            xhi=np.zeros(1, dtype=np.uint64),
            zlo=zlo,
            zhi=zhi,
            coeff=np.array([1.0], dtype=np.float64),
        )


def _get_bit(word_arr: np.ndarray, bit: int) -> np.ndarray:
    return ((word_arr >> np.uint64(bit)) & np.uint64(1)).astype(np.uint8)


def _clear_bit(word_arr: np.ndarray, bit: int) -> np.ndarray:
    return word_arr & ~(np.uint64(1) << np.uint64(bit))


def _set_bit(word_arr: np.ndarray, bit: int, value: np.ndarray) -> np.ndarray:
    cleared = _clear_bit(word_arr, bit)
    return cleared | (value.astype(np.uint64) << np.uint64(bit))


def merge_and_truncate(state: PauliState, budget: TruncationBudget) -> tuple[PauliState, float]:
    """Dedup identical Pauli strings (summing coefficients), then drop terms
    below the coefficient threshold and/or beyond the term-count cap
    (keeping the largest |coefficient| survivors). Returns the new state and
    the total |coefficient| mass dropped (a running truncation-error proxy)."""
    n = len(state.coeff)
    if n == 0:
        return state, 0.0

    keys = np.empty(n, dtype=[("xlo", "u8"), ("xhi", "u8"), ("zlo", "u8"), ("zhi", "u8")])
    keys["xlo"], keys["xhi"] = state.xlo, state.xhi
    keys["zlo"], keys["zhi"] = state.zlo, state.zhi

    uniq, inverse = np.unique(keys, return_inverse=True)
    inverse = inverse.reshape(-1)
    summed = np.zeros(len(uniq), dtype=np.float64)
    np.add.at(summed, inverse, state.coeff)

    total_mass = np.sum(np.abs(summed))

    mask = np.abs(summed) > budget.coeff_threshold
    uniq, summed = uniq[mask], summed[mask]

    if len(summed) > budget.max_terms:
        idx = np.argpartition(-np.abs(summed), budget.max_terms)[: budget.max_terms]
        uniq, summed = uniq[idx], summed[idx]

    dropped_mass = total_mass - np.sum(np.abs(summed))

    new_state = PauliState(
        xlo=np.ascontiguousarray(uniq["xlo"]),
        xhi=np.ascontiguousarray(uniq["xhi"]),
        zlo=np.ascontiguousarray(uniq["zlo"]),
        zhi=np.ascontiguousarray(uniq["zhi"]),
        coeff=summed,
    )
    return new_state, float(dropped_mass)


def apply_rx_layer(state: PauliState, theta: float, budget: TruncationBudget) -> tuple[PauliState, float]:
    """Backpropagate through RX(theta) on every qubit (0..126), merging and
    truncating after each qubit to keep the term count bounded throughout
    the layer, not just at the end."""
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    dropped_total = 0.0

    for q in range(N_QUBITS):
        word, bit = _word_bit(q)
        zword = state.zhi if word == "hi" else state.zlo
        z_bit = _get_bit(zword, bit)
        branch = z_bit == 1
        if not np.any(branch):
            continue

        xword = state.xhi if word == "hi" else state.xlo
        x_bit_branch = _get_bit(xword, bit)[branch]
        coeff_branch = state.coeff[branch]

        # Z-branch: x forced to 0. coeff = c*cos(theta) if was Z(x=0), c*(-sin(theta)) if was Y(x=1).
        coeff_z = coeff_branch * np.where(x_bit_branch == 0, cos_t, -sin_t)
        # Y-branch: x forced to 1. coeff = c*sin(theta) if was Z(x=0), c*cos(theta) if was Y(x=1).
        coeff_y = coeff_branch * np.where(x_bit_branch == 0, sin_t, cos_t)

        def _apply_x(arr_lo, arr_hi, idx, xval):
            arr_lo = arr_lo.copy()
            arr_hi = arr_hi.copy()
            target_lo = arr_lo[idx]
            target_hi = arr_hi[idx]
            if word == "lo":
                target_lo = _set_bit(target_lo, bit, np.full(idx.sum(), xval, dtype=np.uint8))
            else:
                target_hi = _set_bit(target_hi, bit, np.full(idx.sum(), xval, dtype=np.uint8))
            arr_lo[idx] = target_lo
            arr_hi[idx] = target_hi
            return arr_lo, arr_hi

        unbranch = ~branch
        new_xlo = state.xlo[unbranch]
        new_xhi = state.xhi[unbranch]
        new_zlo = state.zlo[unbranch]
        new_zhi = state.zhi[unbranch]
        new_coeff = state.coeff[unbranch]

        base_xlo, base_xhi = state.xlo[branch], state.xhi[branch]
        base_zlo, base_zhi = state.zlo[branch], state.zhi[branch]

        z_xlo, z_xhi = base_xlo.copy(), base_xhi.copy()
        if word == "lo":
            z_xlo = _set_bit(z_xlo, bit, np.zeros(len(z_xlo), dtype=np.uint8))
        else:
            z_xhi = _set_bit(z_xhi, bit, np.zeros(len(z_xhi), dtype=np.uint8))

        y_xlo, y_xhi = base_xlo.copy(), base_xhi.copy()
        if word == "lo":
            y_xlo = _set_bit(y_xlo, bit, np.ones(len(y_xlo), dtype=np.uint8))
        else:
            y_xhi = _set_bit(y_xhi, bit, np.ones(len(y_xhi), dtype=np.uint8))

        xlo_all = np.concatenate([new_xlo, z_xlo, y_xlo])
        xhi_all = np.concatenate([new_xhi, z_xhi, y_xhi])
        zlo_all = np.concatenate([new_zlo, base_zlo, base_zlo])
        zhi_all = np.concatenate([new_zhi, base_zhi, base_zhi])
        coeff_all = np.concatenate([new_coeff, coeff_z, coeff_y])

        state = PauliState(xlo_all, xhi_all, zlo_all, zhi_all, coeff_all)
        state, dropped = merge_and_truncate(state, budget)
        dropped_total += dropped

    return state, dropped_total


def apply_rzz_layer(
    state: PauliState, edges: list[tuple[int, int]], budget: TruncationBudget
) -> tuple[PauliState, float]:
    """Backpropagate through the Clifford RZZ layer (all edges). Clifford:
    single-term-preserving, so no branching/growth -- only need to merge and
    truncate once at the end (edges can still create accidental
    coincidences between previously-distinct terms)."""
    for a, b in edges:
        wa, ba = _word_bit(a)
        wb, bb = _word_bit(b)
        xa_arr = state.xhi if wa == "hi" else state.xlo
        za_arr = state.zhi if wa == "hi" else state.zlo
        xb_arr = state.xhi if wb == "hi" else state.xlo
        zb_arr = state.zhi if wb == "hi" else state.zlo

        xa = _get_bit(xa_arr, ba).astype(np.int64)
        za = _get_bit(za_arr, ba).astype(np.int64)
        xb = _get_bit(xb_arr, bb).astype(np.int64)
        zb = _get_bit(zb_arr, bb).astype(np.int64)

        index = xa * 8 + za * 4 + xb * 2 + zb
        out_xa = _RZZ_OUT_XA[index]
        out_za = _RZZ_OUT_ZA[index]
        out_xb = _RZZ_OUT_XB[index]
        out_zb = _RZZ_OUT_ZB[index]
        sign = _RZZ_OUT_SIGN[index]

        new_xa_arr = _set_bit(xa_arr, ba, out_xa.astype(np.uint8))
        new_za_arr = _set_bit(za_arr, ba, out_za.astype(np.uint8))
        if wa == "hi":
            state = replace(state, xhi=new_xa_arr, zhi=new_za_arr)
        else:
            state = replace(state, xlo=new_xa_arr, zlo=new_za_arr)

        # re-fetch b arrays in case a and b share a word and were just mutated
        xb_arr = state.xhi if wb == "hi" else state.xlo
        zb_arr = state.zhi if wb == "hi" else state.zlo
        new_xb_arr = _set_bit(xb_arr, bb, out_xb.astype(np.uint8))
        new_zb_arr = _set_bit(zb_arr, bb, out_zb.astype(np.uint8))
        if wb == "hi":
            state = replace(state, xhi=new_xb_arr, zhi=new_zb_arr)
        else:
            state = replace(state, xlo=new_xb_arr, zlo=new_zb_arr)

        state = replace(state, coeff=state.coeff * sign)

    state, dropped = merge_and_truncate(state, budget)
    return state, dropped


def expectation_on_zero_state(state: PauliState) -> float:
    """<0...0| O |0...0> = sum of coefficients of terms with no X/Y
    component anywhere (pure I/Z strings), since <0|Z|0>=1, <0|X|0>=<0|Y|0>=0."""
    pure = (state.xlo == 0) & (state.xhi == 0)
    return float(np.sum(state.coeff[pure]))


def run_pauli_propagation(
    edges: list[tuple[int, int]],
    theta_h: float,
    n_steps: int,
    observable_qubit: int | tuple[int, ...],
    budget: TruncationBudget,
) -> dict:
    """Backpropagate a Z or product of Zs through n_steps Trotter steps in
    reverse (RX layer then RZZ layer, per step, since the forward circuit
    applies RZZ then RX), recording the projected expectation value and
    diagnostics after every step."""
    sites = observable_qubit if isinstance(observable_qubit, tuple) else (observable_qubit,)
    state = PauliState.z_product(sites)
    expvals = np.zeros(n_steps + 1)
    n_terms = np.zeros(n_steps + 1, dtype=np.int64)
    dropped_mass = np.zeros(n_steps + 1)
    # Sum of squared coefficients of the retained operator. The untruncated
    # operator has norm_sq = 1 at every step, so 1 - norm_sq is the
    # (Hilbert-Schmidt) weight lost to truncation.
    norm_sq = np.zeros(n_steps + 1)

    expvals[0] = expectation_on_zero_state(state)
    n_terms[0] = len(state)
    norm_sq[0] = float(np.sum(state.coeff**2))

    cum_dropped = 0.0
    for t in range(1, n_steps + 1):
        state, d1 = apply_rx_layer(state, theta_h, budget)
        state, d2 = apply_rzz_layer(state, edges, budget)
        cum_dropped += d1 + d2

        expvals[t] = expectation_on_zero_state(state)
        n_terms[t] = len(state)
        dropped_mass[t] = cum_dropped
        norm_sq[t] = float(np.sum(state.coeff**2))

    return {
        "theta_h": theta_h,
        "expval": expvals,
        "n_terms": n_terms,
        "dropped_mass": dropped_mass,
        "norm_sq": norm_sq,
    }
