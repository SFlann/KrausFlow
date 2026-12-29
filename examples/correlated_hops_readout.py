"""Append an independent relaxation interval after the correlated bath is disconnected."""

import numpy as np
from correlated_hops import expectation, spin_chain, spin_operators
from krausflow import damp_sites


def main():
    # The public solver's first spin is the high bit.
    model = spin_chain(2, g=0.3, Jb=0.25, kappa=[0.1, 0.4])
    result = model.solve(
        [0, 0, 1, 0], [0, 0.1], dt=0.01, kmax=2, samples=32, seed=13, nonlinear=True
    )
    roots = result.roots[-1]
    np.testing.assert_allclose(np.linalg.norm(roots, axis=1), 1, atol=1e-9, rtol=0)
    # Independent repeats of the terminal channel on each final root.
    # This checks the added channel conditional on these particular roots.
    rng = np.random.default_rng(533)
    losses = np.array([0.07, 0.25])
    shots = np.repeat(roots, 256, axis=0).astype(np.complex128)
    for ket in shots:
        damp_sites(ket, losses, rng.random(2))
    rho = shots.T @ shots.conj() / len(shots)
    for spin, loss in enumerate(losses[::-1]):
        excited = spin_operators(2)["sz"][spin] + 0.5 * np.eye(4)
        before = expectation(result.density[-1], excited).real
        after = expectation(rho, excited).real
        expected = (1 - loss) * before
        assert abs(after - expected) < 5 * 0.5 / np.sqrt(len(shots))
        print(f"Spin {spin} population {before:.6f} -> {after:.6f}, expected {expected:.6f}")


if __name__ == "__main__":
    main()
