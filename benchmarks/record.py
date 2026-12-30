"""Convert native benchmark output to labelled JSON with raw samples."""

import argparse
import json
import platform
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
from krausflow import __version__

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("case", choices=["sequential", "ustc"])
parser.add_argument("data", type=Path)
args = parser.parse_args()
fields = {
    "sequential": ["active", "repeat", "sequential_ms", "fused_ms", "ratio", "max_error", "jumps"],
    "ustc": [
        "support",
        "loss",
        "repeat",
        "candidates",
        "krausflow_us",
        "dense_aux_us",
        "ustc_us",
        "max_error",
    ],
}
native = args.case == "ustc"
samples = np.loadtxt(args.data, delimiter=None if native else ",", skiprows=0 if native else 1)
assert samples.shape == ((672, 8) if native else (60, 7))
assert np.isfinite(samples).all()
detail = {
    "date": str(date.today()),
    "version": __version__,
    "os": platform.platform(),
    "compiler": subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
    "bits": 14 if native else 18,
    "trials_per_point": 48 if native else 12,
    "batch_size": 1 if native else 4,
    "columns": fields[args.case],
    "samples": samples.tolist(),
}
if native:
    detail["upstream"] = "IAI-USTC-Quantum/QRAM-Simulator@5846296f98abab2cfd758000f8413493aed1a9d4"
out = Path(__file__).parent / "results" / (args.case + ".json")
out.write_text(json.dumps(detail, indent=2) + "\n")
