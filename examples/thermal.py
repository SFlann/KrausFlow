"""Finite-temperature relaxation plus a separate three-outcome Pauli channel."""

import numpy as np
from krausflow import KrausLayer


def thermal(loss, ground):
    a, b = np.sqrt(1 - loss), np.sqrt(loss)
    return [
        np.sqrt(ground) * np.diag([1, a]),
        np.sqrt(ground) * np.array([[0, b], [0, 0]]),
        np.sqrt(1 - ground) * np.diag([a, 1]),
        np.sqrt(1 - ground) * np.array([[0, 0], [b, 0]]),
    ]


if __name__ == "__main__":
    choices = [
        np.sqrt(0.7) * np.eye(2),
        np.sqrt(0.2) * np.array([[0, 1], [1, 0]]),
        np.sqrt(0.1) * np.diag([1, -1]),
    ]
    layer = KrausLayer([thermal(0.36, 0.6), choices])
    psi = np.array([1, 0, 0, 1j]) / np.sqrt(2)
    labels, path = layer.apply(psi, np.array([0.55, 0.76]))
    assert labels == (1, 1) and path == "fused"
    np.testing.assert_allclose(psi, [1j, 0, 0, 0])
    print(labels, path, psi)
