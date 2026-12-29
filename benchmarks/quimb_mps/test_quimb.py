"""Independent small-state checks for the optional quimb example."""

import sys
from pathlib import Path

import numpy as np
import pytest
import quimb.tensor as qtn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from quimb_mps import damp_mps


def dense(psi):
    return psi.to_dense().reshape([psi.phys_dim()] * psi.L).T.copy().ravel()


def oracle(v, losses, draws):
    """Apply explicit Kraus matrices with the low physical bit visited first."""
    flags = []
    n = len(losses)
    for i, (p, u) in enumerate(zip(losses, draws, strict=True)):
        a = np.moveaxis(v.reshape((2,) * n), n - 1 - i, 0)
        jump = np.tensordot([[0, np.sqrt(p)], [0, 0]], a, axes=1)
        flags.append(u < np.vdot(jump, jump).real)
        stay = np.diag([1, np.sqrt(1 - p)])
        b = jump if flags[-1] else np.tensordot(stay, a, axes=1)
        v = np.moveaxis(b / np.linalg.norm(b), 0, n - 1 - i).ravel()
    return flags, v


@pytest.mark.parametrize(("first", "expected"), [(0.1, True), (0.3, False)])
def test_conditioning(first, expected):
    v = np.array([1, 0, 0, 1j]) / np.sqrt(2)
    psi = qtn.MatrixProductState.from_dense(v, dims=[2, 2])
    flags = damp_mps(psi, [0.4, 0.5], [first, 0.25])
    assert flags.tolist() == [expected, expected]


@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize("chi", [1, 3, 4])
@pytest.mark.parametrize("shape", ["lrp", "plr"])
def test_repeated_sweeps(width, chi, shape):
    psi = qtn.MPS_rand_state(4, chi, phys_dim=1 << width, dtype="complex128", seed=71)
    psi.permute_arrays(shape)
    n = width * psi.L
    v = dense(psi)
    rng = np.random.default_rng(182)
    for losses in (np.zeros(n), rng.uniform(0.02, 0.65, n), np.ones(n)):
        u = rng.random(n)
        flags, v = oracle(v, losses, u)
        assert damp_mps(psi, losses, u, width=width).tolist() == flags
        np.testing.assert_allclose(dense(psi), v, rtol=0, atol=2e-12)


def test_bad_shapes():
    psi = qtn.MPS_rand_state(4, 2, seed=1)
    with pytest.raises(ValueError, match="one loss"):
        damp_mps(psi, [0.1], [0.2])
    with pytest.raises(ValueError, match="physical dimension"):
        damp_mps(psi, [0.1] * 8, [0.2] * 8, width=2)
