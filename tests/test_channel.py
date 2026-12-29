"""Dense independent operators, edge cases and Python buffer contracts."""

from itertools import product

import numpy as np
import pytest
from krausflow import damp, damp_sites


@pytest.mark.parametrize(
    "reference,loss",
    [(ref, p) for ref in (None, 0, 2, 3) for p in (0.013, 0.5, 1.0)]
    + [
        (None, np.array(x))
        for x in ([0.0, 0.01, 0.0, 1.0], [0.01, 0.75, 1.0, 0.3], [0.0, 0.0, 0.0, 0.0])
    ],
)
def test_all_kraus_branches(reference, loss):
    rng = np.random.default_rng(119)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    losses = np.broadcast_to(loss, (4,)).copy()
    if reference is not None:
        losses[reference] = 0
    active = np.flatnonzero(losses)
    kraus = [(np.diag([1, np.sqrt(1 - p)]), np.array([[0, np.sqrt(p)], [0, 0]])) for p in losses]
    states = {}
    for bits in product((0, 1), repeat=len(active)):
        labels = dict(zip(active, bits, strict=True))
        op = np.ones((1, 1))
        for q in reversed(range(4)):
            op = np.kron(op, kraus[q][labels.get(q, 0)])
        states[bits] = op @ psi
    weights = {bits: np.vdot(v, v).real for bits, v in states.items()}
    assert sum(weights.values()) == pytest.approx(1)
    for bits, branch in states.items():
        # Test both sides of every conditional boundary in the Kraus tree.
        draws = np.empty(len(active))
        for i, bit in enumerate(bits):
            group = {b: w for b, w in weights.items() if b[:i] == bits[:i]}
            p = sum(w for b, w in group.items() if b[i]) / sum(group.values())
            draws[i] = p - 1e-11 if bit else p + 1e-11
        actual = psi.copy()
        saved = draws.copy()
        if np.isscalar(loss):
            mask = damp(actual, loss, draws, reference=reference)
        else:
            full_draws = np.zeros(4)
            full_draws[active] = draws
            mask = damp_sites(actual, loss, full_draws)
            np.testing.assert_array_equal(loss, losses)
            np.testing.assert_array_equal(full_draws[active], saved)
        assert mask == sum(b << q for q, b in zip(active, bits, strict=True))
        np.testing.assert_allclose(actual, branch / np.sqrt(weights[bits]), rtol=2e-14, atol=2e-14)
        np.testing.assert_array_equal(draws, saved)


def test_identity_and_boundary():
    state = np.array([0, 1j])
    assert damp(state, 0, np.array([0.0])) == 0
    assert damp(state, 1, np.empty(0), reference=0) == 0
    assert damp(state, 0.5, np.array([0.5])) == 0
    np.testing.assert_allclose(state, [0, 1j])
    assert damp(state, 1, np.array([np.nextafter(1.0, 0.0)])) == 1
    np.testing.assert_allclose(state, [1j, 0])


def test_rejected_inputs_leave_state_unchanged():
    state = np.array([0, 1, 0, 0], complex)
    draws = np.array([0.3, 0.4])
    saved = state.copy()
    for vec, loss, u, ref in [
        (state, np.nan, draws, None),
        (state, -1e-12, draws, None),
        (state, 1.1, draws, None),
        (state, 0.5, draws, -1),
        (state, 0.5, draws[:1], 2),
        (state, 0.5, draws[:1], True),
        (state, 0.5, draws[:1], None),
        (state, 0.5, draws.astype(np.float32), None),
        (state, 0.5, np.array([0.1, 1.0]), None),
        (state, 0.5, np.array([np.nan, 0.3]), None),
        (state, 0.5, state.view(float)[:2], None),
        (state.astype(np.complex64), 0.5, draws, None),
        (state.reshape(2, 2), 0.5, draws, None),
        (state[::2], 0.5, draws[:1], None),
        (state[:3], 0.5, draws, None),
        (np.zeros(2**19, complex), 0.5, np.zeros(19), None),
        (np.zeros(1, complex), 0.5, np.empty(0), None),
    ]:
        with pytest.raises((ValueError, BufferError)):
            damp(vec, loss, u, reference=ref)
    state.flags.writeable = False
    with pytest.raises((ValueError, BufferError)):
        damp(state, 0.4, draws)
    np.testing.assert_array_equal(state, saved)


@pytest.mark.parametrize("value", [0.0, 0.8, np.nan, np.inf])
def test_normalization(value):
    state = np.array([value, 0], complex)
    for loss in [0, 0.3]:
        with pytest.raises(ArithmeticError):
            damp(state, loss, np.array([0.1]))
        np.testing.assert_array_equal(state, [value, 0])


def test_invalid_site_arrays_are_rejected_before_writing():
    state = np.array([0, 0, 0, 1j])
    saved = state.copy()
    valid = np.array([0.0, 0.5])
    for bad in (
        valid[:1],
        np.array([0.0, np.nan]),
        np.array([1.0, -0.1]),
        np.array([0.0, 1.1]),
        np.zeros(4)[::2],
        valid.astype(np.float32),
        state.view(float)[:2],
    ):
        for losses, draws in ((bad, valid), (valid, bad)):
            with pytest.raises((ValueError, BufferError)):
                damp_sites(state, losses, draws)
            np.testing.assert_array_equal(state, saved)
    with pytest.raises(ValueError):
        damp_sites(state, valid[:1], valid[:1])
    with pytest.raises(ValueError):
        damp_sites(state, np.zeros(2), np.ones(2))
    with pytest.raises(ArithmeticError):
        damp_sites(np.zeros_like(state), valid, valid)
    np.testing.assert_array_equal(state, saved)


def test_no_jump_and_multiple_protected_sites():
    state = np.array([1j, 0, 0, 0, 0, 0, 0, 1]) / np.sqrt(2)
    losses = np.array([0.0, 0.75, 0.0])
    losses.flags.writeable = False
    assert damp_sites(state, losses, np.array([0.0, 0.5, 0.0])) == 0
    np.testing.assert_allclose(state, np.array([1j, 0, 0, 0, 0, 0, 0, 0.5]) / np.sqrt(1.25))
