"""A heterodyne QSD interval followed by an independent relaxation interval."""

import numpy as np
import qutip as qt
from krausflow import damp_sites


def main():
    psi = qt.bell_state("00")
    dephasing = np.sqrt(0.5) * qt.tensor(qt.sigmaz(), qt.qeye(2))
    h = 0 * dephasing
    times = [0, 0.15]
    # QuTiP integrates the stochastic equation. Save only the final pure kets.
    runs = qt.ssesolve(
        h,
        psi,
        times,
        sc_ops=[dephasing],
        heterodyne=True,
        ntraj=2048,
        seeds=208,
        options={
            "method": "platen",
            "normalize_output": True,  # Remove integrator norm drift before export.
            "dt": 0.0025,
            "progress_bar": "",
            "keep_runs_results": True,
            "store_states": False,
            "store_final_state": True,
        },
    )
    # Dephasing ends here. QuTiP's rightmost tensor factor is bit 0.
    duration = 0.3
    rates = np.array([0.25, 1.3])
    losses = -np.expm1(-duration * rates)
    rng = np.random.default_rng(720)
    states = np.stack([ket.full().ravel() for ket in runs.runs_final_states])
    np.testing.assert_allclose(np.linalg.norm(states, axis=1), 1, atol=1e-12, rtol=0)
    for ket in states:
        damp_sites(ket, losses, rng.random(2))

    # Independent master-equation reference for the same two time windows.
    rho = qt.mesolve(h, psi, times, c_ops=[dephasing]).final_state
    jumps = [
        np.sqrt(rates[0]) * qt.tensor(qt.qeye(2), qt.destroy(2)),
        np.sqrt(rates[1]) * qt.tensor(qt.destroy(2), qt.qeye(2)),
    ]
    target = qt.mesolve(h, rho, [0, duration], c_ops=jumps).final_state.full()
    projectors = states[:, :, None] * states[:, None, :].conj()
    errors = np.abs(projectors.mean(axis=0) - target)
    stderr = projectors.std(axis=0, ddof=1) / np.sqrt(len(states))
    # A sampling check with a small numerical integration allowance.
    assert np.all(errors <= 5 * stderr + 2e-4)
    print(f"{len(states)} trajectories, largest density entry error {errors.max():.6f}")


if __name__ == "__main__":
    main()
