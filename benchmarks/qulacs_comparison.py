"""Time equal dense inputs with prebuilt channels and check the exact density matrix."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import qulacs
from krausflow import __version__, _native, damp, damp_sites
from qulacs.gate import AmplitudeDampingNoise

SEED, RATE, SLOT = 3012, 0.15, 0.05


def order(times, rep):
    return reversed(times) if rep % 2 else iter(times)


def comparison(times, baseline):
    ratios = [x / y for x, y in zip(times[baseline], times["cpp"], strict=True)]
    return {
        "batch_ns": times,
        "median_speedup": median(ratios),
        "paired_speedup_range": [min(ratios), max(ratios)],
        "median_batch_ns": {k: median(v) for k, v in times.items()},
    }


def profile(n, scale, per_site):
    losses = scale * np.linspace(0.5, 1.5, n) if per_site else np.full(n, scale)
    losses[n // 2] = 0
    if per_site:
        losses[1] = 0
    return losses


def qulacs_channel(losses, seed):
    # Prebuild the entire channel to give both implementations one call per interval.
    circuit = qulacs.QuantumCircuit(len(losses))
    for q, loss in enumerate(losses):
        if loss > 0:
            circuit.add_gate(AmplitudeDampingNoise(q, loss, seed + q))
    return circuit


def density_check(per_site):
    """Recover the native channel from its sampling boundaries, independent of its formula."""
    n = 6
    losses = profile(n, 0.35, per_site)
    rng = np.random.default_rng(SEED)
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    psi /= np.linalg.norm(psi)
    exact = qulacs.DensityMatrix(n)
    exact.load(np.outer(psi, psi.conj()))
    qulacs_channel(losses, SEED).update_quantum_state(exact)
    sites = np.flatnonzero(losses).tolist()
    mixture = np.zeros((len(psi), len(psi)), dtype=complex)
    draws = np.zeros(n)

    def visit(depth, probability):
        if depth == len(sites):
            state = psi.copy()
            damp_sites(state, losses, draws)
            mixture[:] += probability * np.outer(state, state.conj())
            return
        # Later draws cannot affect this bit. Locate the jump threshold
        # conditioned on each earlier branch, then visit both children.
        q = sites[depth]
        lo, hi = 0.0, 1.0
        for _ in range(48):
            draws[q] = (lo + hi) / 2
            mask = damp_sites(psi.copy(), losses, draws)
            if mask & (1 << q):
                lo = draws[q]
            else:
                hi = draws[q]
        p = (lo + hi) / 2
        draws[q] = p / 2
        visit(depth + 1, probability * p)
        draws[q] = (1 + p) / 2
        visit(depth + 1, probability * (1 - p))

    visit(0, 1.0)
    target = exact.get_matrix()
    np.testing.assert_allclose(mixture, target, atol=1e-13, rtol=1e-13)
    return {
        "sites": n,
        "losses": losses.tolist(),
        "branches": 2 ** len(sites),
        "max_entry_error": float(np.max(np.abs(mixture - target))),
    }


def check_qulacs(psi, n, per_site):
    # A generic dense input has support on every basis vector. For 0 < loss < 1
    # the bits forced to zero therefore identify the jump mask unambiguously.
    # Qulacs owns its RNG. Replay its selected branch outside the timer.
    state = qulacs.QuantumState(n)
    largest = 0.0
    jumps = 0
    for loss in (-np.expm1(-RATE * SLOT), 0.45):
        losses = profile(n, loss, per_site)
        circuit = qulacs_channel(losses, SEED + 100)
        for _ in range(4):
            state.load(psi)
            circuit.update_quantum_state(state)
            target = state.get_vector()
            draws = []
            for q in range(n):
                if per_site or q != n // 2:
                    excited = target.reshape(-1, 2, 1 << q)[:, 1]
                    draws.append(np.nextafter(1.0, 0.0) if excited.any() else 0.0)
            actual = psi.copy()
            if per_site:
                mask = damp_sites(actual, losses, np.array(draws))
            else:
                mask = damp(actual, loss, np.array(draws), reference=n // 2)
            jumps += mask.bit_count()
            np.testing.assert_allclose(actual, target, atol=2e-12, rtol=2e-12)
            largest = max(largest, float(np.max(np.abs(target - actual))))
    return {"replayed_branches": 8, "jumps": jumps, "max_amplitude_error": largest}


def interval_benchmark(n, count, repeats, per_site):
    reference = n // 2
    rng = np.random.default_rng(SEED + n)
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    psi /= np.linalg.norm(psi)
    check = check_qulacs(psi, n, per_site)
    loss = -np.expm1(-RATE * SLOT)
    losses = profile(n, loss, per_site)
    circuit = qulacs_channel(losses, SEED)
    original = qulacs.QuantumState(n)
    original.load(psi)
    update = circuit.update_quantum_state
    times = {"qulacs": [], "cpp": []}

    # Equal fresh inputs, no Python conversion, state preparation or circuit
    # construction in either timer. Both timers include generating random draws.
    for rep in range(-1, repeats):
        for name in order(times, rep):
            if name == "qulacs":
                states = [original.copy() for _ in range(count)]
                start = perf_counter_ns()
                for state in states:
                    update(state)
            else:
                states = [psi.copy() for _ in range(count)]
                start = perf_counter_ns()
                if per_site:
                    for state in states:
                        damp_sites(state, losses, rng.random(n))
                else:
                    for state in states:
                        damp(state, loss, rng.random(n - 1), reference=reference)
            elapsed = perf_counter_ns() - start
            if rep >= 0:
                times[name].append(elapsed)
            del states
    return {
        "sites": n,
        "losses": losses.tolist(),
        "intervals_per_batch": count,
        "validation": check,
        **comparison(times, "qulacs"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--per-site", action="store_true", help="unequal losses and two protected sites"
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    names = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "QULACS_NUM_THREADS",
    )
    result = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "qulacs": qulacs.__version__,
        "krausflow": __version__,
        "extension_sha256": hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest(),
        "threads": {name: os.getenv(name) for name in names},
        "seed": SEED,
        "repeats": args.repeats,
        "per_site": args.per_site,
        "density_check": density_check(args.per_site),
        "intervals": {},
    }
    for n, batch in [(6, 1024), (10, 256), (14, 32), (18, 4)]:
        data = interval_benchmark(n, batch, args.repeats, args.per_site)
        result["intervals"][n] = data
        print(n, data["median_speedup"], data["validation"], flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
