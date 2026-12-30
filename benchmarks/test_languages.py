"""Keep both NumPy baselines in lockstep with the native trajectories."""

from itertools import pairwise, permutations

import numpy as np
import pytest
from languages import implementations, run


@pytest.mark.parametrize("model", ["Damping", "Thermal", "Pauli", "Weak X"])
def test_matched_inputs(model):
    # The driver checks the complete state and the outcome record on every call.
    row = run(model, n=4, count=2, repeats=4)
    methods = {"Python", "NumPy abs", "NumPy components", "KrausFlow"}
    assert set(row["microseconds"]) == methods
    assert all(set(position) == methods for position in zip(*row["orders"], strict=True))
    neighbors = {pair for order in row["orders"] for pair in pairwise(order)}
    assert neighbors == set(permutations(methods, 2))


@pytest.mark.parametrize("draw, expected_mask", [(0.0, 0b1001), (0.9, 0)])
def test_damping_jump_and_no_jump(draw, expected_mask):
    # Sites 1 and 2 are protected in the four-qubit benchmark.
    for name, call in implementations("Damping", 4).items():
        state = np.zeros(16, dtype=complex)
        state[-1] = 1j
        assert call(state, np.full(4, draw)) == expected_mask, name
        target = np.zeros_like(state)
        target[15 ^ expected_mask] = 1j
        np.testing.assert_allclose(state, target, atol=1e-14, err_msg=name)
