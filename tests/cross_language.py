"""Write temporary inputs and expected Python results for the Julia ABI check."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from krausflow import damp, damp_sites

root = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(2797)
with tempfile.TemporaryDirectory() as tmp:
    bundle = Path(tmp) / "cases.bin"
    with bundle.open("wb") as out:
        for n in (1, 2, 5, 10, 14, 18):
            for reference in (None, 0, n - 1):
                for loss in (0.0, 0.003, 0.4, 1.0):
                    state = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
                    state /= np.linalg.norm(state)
                    draws = rng.random(n - int(reference is not None))
                    np.array([n, -1 if reference is None else reference], dtype=np.int32).tofile(
                        out
                    )
                    np.array([loss]).tofile(out)
                    state.tofile(out)
                    draws.tofile(out)
                    mask = damp(state, loss, draws, reference=reference)
                    np.array([mask], dtype=np.uint32).tofile(out)
                    state.tofile(out)
            # Sentinel -2 selects the full-width vector ABI.
            for _ in range(4):
                state = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
                state /= np.linalg.norm(state)
                losses, draws = rng.random(n), rng.random(n)
                losses[1::3] = 0
                np.array([n, -2], dtype=np.int32).tofile(out)
                losses.tofile(out)
                state.tofile(out)
                draws.tofile(out)
                mask = damp_sites(state, losses, draws)
                np.array([mask], dtype=np.uint32).tofile(out)
                state.tofile(out)
    julia = sys.argv[1] if len(sys.argv) > 1 else "julia"
    subprocess.run(
        [
            julia,
            "--startup-file=no",
            f"--project={root}",
            str(root / "test/cross_language.jl"),
            str(bundle),
        ],
        check=True,
    )
