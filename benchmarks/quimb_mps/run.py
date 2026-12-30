"""Matched single-thread MPS and dense damping sweeps. See benchmarks/README.md."""

import hashlib
import json
import os
import platform
import sys
from datetime import date
from math import sqrt
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import krausflow
import numpy as np
import quimb
import quimb.tensor as qtn
import scipy

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "build" / "mps-inputs"
RESULTS = ROOT / "benchmarks" / "results"
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "benchmarks"))
from quimb_mps import sweep
from reference import damp_numpy

WARMUPS, REPEATS = 3, 21


def direct(v, losses, draws):
    """Specialized NumPy update for normalized input. No population table."""
    mask = 0
    for q, p in enumerate(losses):
        if p == 0:
            continue
        d = 1 << q
        pairs = v.reshape(-1, 2, d)
        g, e = pairs[:, 0, :], pairs[:, 1, :]
        pop = np.vdot(e, e).real
        if draws[q] < p * pop:
            mask |= d
            np.multiply(e, 1 / sqrt(pop), out=g)
            e.fill(0)
        else:
            a = 1 / sqrt(1 - p * pop)
            g *= a
            e *= a * sqrt(1 - p)
    return mask


def lean_sweep(m, p, u):
    """Ordinary one-site quimb control. No packing or zero-loss spectators."""
    flags = np.empty(m.L, dtype=bool)
    moves = local = 0
    for i in range(m.L):
        t = m[i]
        if t.inds[-1] != m.site_ind(i):
            raise ValueError("expected the physical index last")
        a = t.data
        start = perf_counter_ns()
        e = a[..., 1]
        pop = np.vdot(e, e).real
        flags[i] = u[i] < p[i] * pop
        if flags[i]:
            np.multiply(e, 1 / sqrt(pop), out=a[..., 0])
            e.fill(0)
        else:
            c = 1 / sqrt(1 - p[i] * pop)
            a[..., 0] *= c
            e *= c * sqrt(1 - p[i])
        local += perf_counter_ns() - start
        t.modify(data=a)
        if i + 1 < m.L:
            start = perf_counter_ns()
            m.left_canonize_site(i)
            moves += perf_counter_ns() - start
    return flags, local, moves


def fixture(chi, width):
    # Read link dimensions and one tensor at a time, in (left, right, physical) order.
    data = []
    with (INPUT / f"chi-{chi}.bin").open("rb") as f:
        for _ in range(48):
            left, right = map(int, np.fromfile(f, "<i4", 2))
            data.append(np.fromfile(f, "<c16", left * right * 2).reshape(left, right, 2))
        assert f.read(1) == b""
    grouped = []
    for i in range(0, len(data), width):
        a = data[i]
        for b in data[i + 1 : i + width]:
            # The first physical qubit must remain the low bit of the combined index.
            a = np.einsum("lmp,mrq->lrqp", a, b, optimize=True).reshape(a.shape[0], b.shape[1], -1)
        grouped.append(np.ascontiguousarray(a))
    grouped[0] = grouped[0][0]
    grouped[-1] = grouped[-1][:, 0, :]
    return qtn.MatrixProductState(grouped, shape="lrp")


def dense_state(m):
    # quimb orders sites most-significant first, while the kernel visits bit zero first.
    return m.to_dense().reshape([m.phys_dim()] * m.L).T.copy().ravel()


def run_case(initial, width, p, draws, *, chi, historical=None):
    kernels = {"direct": direct, "fused_numpy": damp_numpy, "krausflow": krausflow.damp_sites}
    methods = list(kernels)
    if width == 1:
        methods.append("lean")
    small = historical is None
    if small:
        vector = dense_state(initial)
        methods.append("dense")
    assert abs(initial.H @ initial - 1) < 1e-11
    samples = []
    for trial, u in enumerate(draws):
        start = trial % len(methods)
        order = methods[start:] + methods[:start]
        outputs, events, records = {}, {}, {}
        for key in order:
            # Cloning the starting state and generating randomness are outside the clock.
            m = vector.copy() if key == "dense" else initial.copy(deep=True)
            if key == "dense":
                t0 = perf_counter_ns()
                mask = krausflow.damp_sites(m, p, u)
                elapsed = perf_counter_ns() - t0
                flags = [bool(mask & (1 << i)) for i in range(len(p))]
                local, moves = elapsed, 0
            else:
                t0 = perf_counter_ns()
                if key == "lean":
                    flags, local, moves = lean_sweep(m, p, u)
                else:
                    flags, local, moves = sweep(m, p, u, width, kernels[key])
                elapsed = perf_counter_ns() - t0
            events[key] = (np.flatnonzero(flags) + 1).tolist()
            records[key] = {"total_ns": elapsed, "kernel_ns": local, "move_ns": moves}
            outputs[key] = m
        assert all(e == events["direct"] for e in events.values()), events
        if small:
            error = max(
                float(np.max(np.abs(dense_state(m) - outputs["dense"])))
                for k, m in outputs.items()
                if k != "dense"
            )
        else:
            error = max(float(abs(outputs["direct"].H @ m - 1)) for m in outputs.values())
            error = max(error, max(float(abs(m.H @ m - 1)) for m in outputs.values()))
        assert error < 1e-10, error
        if trial < WARMUPS:
            continue
        if not small:
            expected = historical["samples"][trial - WARMUPS]["jumps"]
            assert expected == events["direct"], (chi, width, trial, expected, events)
        samples.append(
            {"order": order, "jumps": events["direct"], "error": error, "records": records}
        )
    summary = {
        k: round(median(t["records"][k]["total_ns"] for t in samples) / 1e6, 3) for k in methods
    }
    print(len(p), chi, width, "ms", summary, flush=True)
    return {"n": len(p), "chi": chi, "width": width, "samples": samples}


def main():
    limits = {
        k: os.environ[k]
        for k in (
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "OMP_NUM_THREADS",
            "NUMBA_NUM_THREADS",
            "QUIMB_NUM_THREAD_WORKERS",
        )
    }
    assert set(limits.values()) == {"1"}
    noise = np.fromfile(INPUT / "noise.bin", "<f8")
    p, draws = noise[:48], noise[48:].reshape(WARMUPS + REPEATS, 48)
    previous = json.loads((RESULTS / "itensor.json").read_text())["rows"]
    rows = []
    for ref in previous:
        chi, width = ref["chi"], ref["width"]
        m = fixture(chi, width)
        rows.append(run_case(m, width, p, draws, chi=chi, historical=ref))
    # A direct dense comparison is only meaningful where both representations fit.
    for n in (6, 10, 12, 14, 16, 18):
        chi = 16
        m = qtn.MPS_rand_state(n, chi, dtype="complex128", seed=27128 + n)
        m.right_canonicalize_(normalize=True)
        u = np.random.default_rng(27128).random((WARMUPS + REPEATS, n))
        rows.append(run_case(m, 1, np.linspace(0.04, 0.24, n), u, chi=chi))
    metadata = {
        "date": str(date.today()),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "quimb": quimb.__version__,
        "krausflow": krausflow.__version__,
        "threads": limits,
        "fused_numpy_populations": "real**2 + imag**2",
        "warmups": WARMUPS,
        "repeats": REPEATS,
        "fixture_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(INPUT.glob("*.bin"))
        },
    }
    # Keep one trial per line so the raw record can be diffed and inspected.
    lines = ['{"metadata": ' + json.dumps(metadata) + ', "rows": [']
    for i, row in enumerate(rows):
        trials = row.pop("samples")
        lines.append(json.dumps(row)[:-1] + ', "samples": [')
        lines.append(",\n".join(map(json.dumps, trials)))
        lines.append("]}" + ("," if i + 1 < len(rows) else ""))
    lines.append("]}")
    (RESULTS / "quimb.json").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
