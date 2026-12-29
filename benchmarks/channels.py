"""Prebuilt general CPTP gates against KrausFlow. Check the exact small density matrix."""

import hashlib
import json
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import krausflow as kf
import numpy as np
import qulacs
from krausflow import _native
from languages import channels
from qulacs.gate import CPTP, DenseMatrix
from qulacs_comparison import comparison, order


def circuit(sets):
    out = qulacs.QuantumCircuit(len(sets))
    for q, site in enumerate(sets):
        out.add_gate(CPTP([DenseMatrix(q, np.asarray(k, dtype=complex)) for k in site]))
    return out


def check(name):
    sets = channels(name, 3)
    layer = kf.KrausLayer(sets)
    rng = np.random.default_rng(831)
    x = rng.normal(size=8) + 1j * rng.normal(size=8)
    x /= np.linalg.norm(x)
    rho = qulacs.DensityMatrix(3)
    rho.load(np.outer(x, x.conj()))
    circuit(sets).update_quantum_state(rho)
    weights = {}
    for labels in product(*(range(len(s)) for s in sets)):
        k = np.eye(1)
        for site, j in reversed(list(zip(sets, labels, strict=True))):
            k = np.kron(k, site[j])
        weights[labels] = np.linalg.norm(k @ x) ** 2
    mixture = np.zeros((8, 8), complex)
    for labels, p in weights.items():
        if p == 0:
            continue
        draws = np.empty(3)
        for q, j in enumerate(labels):
            marginal = np.zeros(len(sets[q]))
            for path, w in weights.items():
                if path[:q] == labels[:q]:
                    marginal[path[q]] += w
            draws[q] = (marginal[:j].sum() + 0.5 * marginal[j]) / marginal.sum()
        state = x.copy()
        assert layer.apply(state, draws)[0] == labels
        mixture += p * np.outer(state, state.conj())
    error = float(np.max(np.abs(mixture - rho.get_matrix())))
    assert error < 1e-12
    return error


def measure(name, n, count):
    sets = channels(name, n)
    c = circuit(sets)
    layer = kf.KrausLayer(sets)
    rng = np.random.default_rng(941 + n)
    x = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    x /= np.linalg.norm(x)
    source = qulacs.QuantumState(n)
    source.load(x)
    times = {"qulacs": [], "cpp": []}
    for rep in range(-1, 10):
        for kind in order(times, rep):
            inputs = [(source if kind == "qulacs" else x).copy() for _ in range(count)]
            t = perf_counter_ns()
            if kind == "qulacs":
                for state in inputs:
                    c.update_quantum_state(state)
            else:
                for state in inputs:
                    layer.apply(state, rng.random(n))
            elapsed = perf_counter_ns() - t
            if rep >= 0:
                times[kind].append(elapsed)
            del inputs
    return {"model": name, "n": n, "count": count, **comparison(times, "qulacs")}


if __name__ == "__main__":
    models = ("Thermal", "Pauli", "Weak X")
    result = {
        "qulacs": qulacs.__version__,
        "krausflow": kf.__version__,
        "sha256": hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest(),
        "density_error": {name: check(name) for name in models},
        "rows": [],
    }
    for name in models:
        for n, batch in [(6, 512), (10, 128), (14, 16), (18, 3)]:
            row = measure(name, n, batch)
            print(name, n, row["median_speedup"], flush=True)
            result["rows"].append(row)
    (Path(__file__).parent / "results/channels.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
