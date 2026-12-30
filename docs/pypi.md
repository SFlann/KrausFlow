# KrausFlow

A small C++17 kernel for sampling a layer of independent single-qubit noise on a dense state vector. The Python extension updates a NumPy array in place and returns the sampled outcomes. Your simulator supplies the state, the noise model and the random draws.

## Install

```sh
python -m pip install --pre krausflow
```

Requires Python 3.10+ and NumPy. Building from source also requires a C++17 compiler. This is a research alpha.

## Replay a damping trajectory

```python
import numpy as np
from krausflow import damp_sites

psi = np.array([1, 0, 0, 1j], dtype=np.complex128) / np.sqrt(2)
losses = np.array([0.4, 0.5])
draws = np.array([0.1, 0.75])
mask = damp_sites(psi, losses, draws)
assert mask == 1
np.testing.assert_allclose(psi, [0, 0, 1j, 0])
```

Bit 0 is the least significant bit. The first qubit jumps. The second stays excited. For a fresh trajectory supply one uniform draw in [0, 1) per site, including any zero-loss sites. Start from a fresh copy of the initial state to repeat an experiment.

## Use other local channels

```python
import numpy as np
from krausflow import KrausLayer

reset = [np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]])]
phase = [np.sqrt(0.8) * np.eye(2), np.sqrt(0.2) * np.diag([1, -1])]
layer = KrausLayer([reset, phase])
psi = np.array([1, 0, 0, 1j]) / np.sqrt(2)
labels, path = layer.apply(psi, np.array([0.7, 0.9]))
assert labels == (1, 1) and path == "fused"
np.testing.assert_allclose(psi, [0, 0, -1j, 0])
```

Each site accepts its own trace-preserving set of 2×2 Kraus matrices. Reuse the layer with new states and draws. Labels are zero-based within each set. Diagonal and anti-diagonal matrices support fused sampling. Other local operators use sequential complex updates.

Calls are single-threaded and hold the GIL on standard CPython. Give each trajectory exclusive access to its state during the update. For parallel simulation in Python, benchmark batches of independent trajectories in separate processes.

The state may be entangled. Use a normalized, writable, contiguous complex128 vector of length 2ⁿ for 1–18 qubits and separate contiguous float64 arrays for losses and draws. KrausFlow samples a specified channel. It does not integrate a master equation or implement correlated multi-qubit channels.

[Source, C++ and Julia examples](https://github.com/SFlann/KrausFlow) · [Algorithm](https://github.com/SFlann/KrausFlow/blob/main/docs/algorithm.md) · [Benchmarks](https://github.com/SFlann/KrausFlow/tree/main/benchmarks)
