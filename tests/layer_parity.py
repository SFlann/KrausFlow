"""Serialize little-endian row-major fixtures for a separate Julia process."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from krausflow import KrausLayer

root = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(713)
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "layers.bin"
    with path.open("wb") as f:
        for n in (1, 2, 5, 10, 18):
            for arbitrary in (False, True):
                for r in range(3):
                    sets = []
                    for q in range(n):
                        count = 1 + (q + r) % 4
                        if arbitrary:
                            m = rng.normal(size=(2 * count, 2)) + 1j * rng.normal(
                                size=(2 * count, 2)
                            )
                            ops = np.linalg.qr(m)[0].reshape(count, 2, 2)
                        else:
                            values = rng.normal(size=(count, 2)) + 1j * rng.normal(size=(count, 2))
                            values /= np.linalg.norm(values, axis=0)
                            ops = np.stack(
                                [np.diag(v)[:: (-1 if j % 2 else 1)] for j, v in enumerate(values)]
                            )
                        sets.append(ops)
                    x = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
                    x /= np.linalg.norm(x)
                    draws = rng.random(n)
                    np.array([n, int(not arbitrary), *map(len, sets)], np.int32).tofile(f)
                    np.concatenate(sets).tofile(f)
                    draws.tofile(f)
                    x.tofile(f)
                    labels, mode = KrausLayer(sets).apply(x, draws)
                    assert (mode == "fused") == (not arbitrary)
                    np.asarray(labels, np.uint32).tofile(f)
                    x.tofile(f)
    subprocess.run(
        [
            sys.argv[1] if len(sys.argv) > 1 else "julia",
            "--startup-file=no",
            f"--project={root}",
            str(root / "test/layer_parity.jl"),
            str(path),
        ],
        check=True,
    )
