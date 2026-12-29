"""Export a Bloqade state and apply an independent idle interval."""

import numpy as np
from bloqade import squin
from bloqade.pyqrack import StackMemorySimulator
from krausflow import damp


@squin.kernel
def bell():
    q = squin.qalloc(2)
    squin.h(q[0])
    squin.cx(q[0], q[1])
    return q


def main():
    sim = StackMemorySimulator(min_qubits=2)
    state = np.asarray(sim.state_vector(bell), dtype=np.complex128)
    # PyQrack may export at single precision. Check the preparation, then normalize.
    np.testing.assert_allclose(np.abs(state) ** 2, [0.5, 0, 0, 0.5], atol=1e-6)
    state /= np.linalg.norm(state)
    reference = 1
    loss = 0.4
    jumps = damp(state, loss, np.array([0.1]), reference=reference)
    assert jumps == 1
    np.testing.assert_allclose(np.abs(state) ** 2, [0, 0, 1, 0], atol=1e-12)
    print("Post-idle probabilities with protected bit 1", np.abs(state) ** 2)


if __name__ == "__main__":
    main()
