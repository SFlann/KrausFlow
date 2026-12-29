"""The same deterministic branch as bell.cpp and bell.jl."""

import numpy as np
from krausflow import damp

state = np.array([1, 0, 0, 1], dtype=np.complex128) / np.sqrt(2)
mask = damp(state, 0.4, np.array([0.1]), reference=1)
assert mask == 1
np.testing.assert_allclose(state, [0, 0, 1, 0])
print("jump mask", mask, "amplitude at |10>", state[2])
