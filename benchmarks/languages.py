"""Matched-input language comparison. Run from a built Python environment."""

import hashlib
import json
import platform
from datetime import date
from pathlib import Path
from time import perf_counter_ns

import krausflow as kf
import numpy as np
from krausflow import _native
from reference import (
    component_squares,
    damp_numpy,
    damp_python,
    fused,
    magnitude_squared,
    sequential,
)

HERE = Path(__file__).parent


def channels(name, n):
    eye = np.eye(2)
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1.0, -1.0])
    if name == "Pauli":
        return [
            [np.sqrt(p) * u for p, u in zip([0.79, 0.05, 0.07, 0.09], [eye, x, y, z], strict=True)]
        ] * n
    if name == "Thermal":
        # Generalized amplitude damping. Equilibrium ground population is 0.7.
        def thermal(p):
            a, b = np.sqrt(1 - p), np.sqrt(p)
            return [
                np.sqrt(0.7) * np.diag([1, a]),
                np.sqrt(0.7) * np.array([[0, b], [0, 0]]),
                np.sqrt(0.3) * np.diag([a, 1]),
                np.sqrt(0.3) * np.array([[0, 0], [b, 0]]),
            ]

        return [thermal(p) for p in np.linspace(0.08, 0.35, n)]
    if name == "Weak X":
        return [
            [(np.sqrt(0.8) * eye + sign * np.sqrt(0.2) * x) / np.sqrt(2) for sign in (1, -1)]
        ] * n
    raise ValueError(name)


def implementations(name, n):
    if name == "Damping":
        p = -np.expm1(-0.15 * 0.05) * np.linspace(0.5, 1.5, n)
        p[1] = p[n // 2] = 0
        lst = p.tolist()
        return {
            "Python": lambda x, u: damp_python(x, lst, u.tolist()),
            "NumPy abs": lambda x, u: damp_numpy(x, p, u, magnitude_squared),
            "NumPy components": lambda x, u: damp_numpy(x, p, u, component_squares),
            "KrausFlow": lambda x, u: kf.damp_sites(x, p, u),
        }
    ops = channels(name, n)
    layer = kf.KrausLayer(ops)
    flat = [[k.ravel().tolist() for k in site] for site in ops]
    ref = sequential if name == "Weak X" else fused

    def native(x, u):
        labels, path = layer.apply(x, u)
        assert path == ("sequential" if ref == sequential else "fused")
        return labels

    return {
        "Python": lambda x, u: ref(x, flat, u.tolist()),
        "NumPy abs": lambda x, u: ref(x, flat, u.tolist(), magnitude_squared),
        "NumPy components": lambda x, u: ref(x, flat, u.tolist(), component_squares),
        "KrausFlow": native,
    }


def run(name, n, count, repeats):
    impl = implementations(name, n)
    rng = np.random.default_rng(633 + n)
    state = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    state /= np.linalg.norm(state)
    results = {k: [] for k in impl}
    # Balance timing position and immediate predecessor over each four batches.
    methods = list(impl)
    assert len(methods) == 4 and repeats % 4 == 0
    orders = [[methods[(i + shift) % 4] for i in (0, 1, 3, 2)] for shift in range(4)]
    jumps = 0
    error = 0.0
    for r in range(-1, repeats):
        draws = [rng.random(n) for _ in range(count)]
        outputs = {}
        for k in orders[r % len(orders)]:
            call = impl[k]
            inputs = [state.copy() for _ in draws]
            start = perf_counter_ns()
            labels = [call(x, u) for x, u in zip(inputs, draws, strict=True)]
            elapsed = perf_counter_ns() - start
            if r >= 0:
                results[k].append(elapsed / count / 1000)
            outputs[k] = (labels, inputs)
        if r >= 0 and name == "Damping":
            jumps += sum(mask != 0 for mask in outputs["KrausFlow"][0])
        for k in methods:
            if k == "KrausFlow":
                continue
            assert outputs[k][0] == outputs["KrausFlow"][0]
            for x, y in zip(outputs[k][1], outputs["KrausFlow"][1], strict=True):
                error = max(error, float(np.max(np.abs(x - y))))
                np.testing.assert_allclose(x, y, atol=2e-12, rtol=2e-12)
    print(name, n, {k: round(float(np.median(v)), 3) for k, v in results.items()}, flush=True)
    row = {
        "model": name,
        "n": n,
        "count": count,
        "repeats": repeats,
        "orders": orders,
        "microseconds": results,
        "max_error": error,
    }
    if name == "Damping":
        row["trajectories_with_jumps"] = jumps
    return row


if __name__ == "__main__":
    meta = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "numpy": np.__version__,
        "version": kf.__version__,
        "sha256": hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest(),
        "date": str(date.today()),
        "warmups": 1,
        "seed_base": 633,
        "rows": [],
    }
    for name in ("Damping", "Thermal", "Pauli", "Weak X"):
        for n, count in [(6, 64), (10, 16), (14, 3), (18, 1)]:
            meta["rows"].append(run(name, n, count, 48 if name == "Damping" else 12))
            (HERE / "results/languages.json").write_text(json.dumps(meta, indent=2) + "\n")
