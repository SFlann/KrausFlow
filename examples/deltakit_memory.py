"""Apply an idle to |111> and use Deltakit's detector and observable definitions."""

import deltakit_stim
import numpy as np
from deltakit_circuit import Circuit
from krausflow import damp_sites


def main():
    template = deltakit_stim.Circuit("""
        X 0 1 2
        TICK
        M 0 1 2
        DETECTOR rec[-3] rec[-2]
        DETECTOR rec[-2] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-3]
    """)
    memory = Circuit.from_stim_circuit(template)
    converter = memory.as_stim_circuit().compile_m2d_converter()
    # For this basis input each trajectory has a deterministic terminal Z record.
    # The converter compares those bits with the ideal |111> reference.
    shots = 20_000
    # Illustrative calibration in microseconds, ordered by measurement bit.
    t1 = np.array([35.0, 52.0, 80.0])
    losses = -np.expm1(-8.0 / t1)
    rng = np.random.default_rng(815)
    raw = np.empty((shots, 3), dtype=bool)
    for row in raw:
        state = np.zeros(8, complex)
        state[7] = 1
        damp_sites(state, losses, rng.random(3))
        basis = int(np.argmax(np.abs(state)))
        row[:] = [(basis >> q) & 1 for q in range(3)]

    det, obs = converter.convert(measurements=raw, separate_observables=True)
    np.testing.assert_array_equal(det, raw[:, :-1] ^ raw[:, 1:])
    np.testing.assert_array_equal(obs[:, 0], ~raw[:, 0])
    # Only the syndrome 10 makes a minimum-weight decoder flip bit zero.
    predicted = det[:, 0] & ~det[:, 1]
    failures = np.mean(predicted ^ obs[:, 0])
    a, b, c = losses
    exact = a * b + b * c + c * a - 2 * a * b * c
    assert abs(failures - exact) < 5 * np.sqrt(exact * (1 - exact) / shots)
    print(f"Repetition memory failure {failures:.5f}, exact {exact:.5f} over {shots} shots")


if __name__ == "__main__":
    main()
