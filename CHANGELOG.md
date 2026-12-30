# Changelog

## 0.2.0a2 · 30 December 2026

First public [PyPI release](https://pypi.org/project/krausflow/0.2.0a2/).

- Reject a selected branch when its squared norm is too small for reliable normalisation. The damping, fused and sequential paths leave the caller's state and output buffers intact on failure. Added regression tests in C++, Python and Julia.
- Include the MIT licence with the native SDK, source distribution and Python wheels. Use a self-contained description on PyPI.
- Add checks for installed C and C++ consumers, cross-language trajectory replay, native sanitizers and package contents. The [release workflow](docs/releasing.md) builds and tests distributions on request.
- Repeat the dense and tensor-network experiments on alpha 2. The dense comparison now checks two vectorized NumPy implementations against identical trajectories and reports the paired gains for both.
- Execute installed C and C++ examples on all three CI platforms, exercise Julia 1.10 and 1.12, and report native test failures with case details. Document the Python GIL and buffer ownership.

## 0.2.0a1 · Research prototype

- Added a C++17 damping kernel and reusable layers of local Kraus operators. The C ABI, Python extension and Julia package share the implementation.
- Recorded [benchmarks](benchmarks/README.md) for dense states and optional matrix product state adapters.
