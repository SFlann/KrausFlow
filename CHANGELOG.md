# Changelog

## 0.2.0a2 · Unreleased

- Reject a selected branch when its squared norm is too small for reliable normalisation. The damping, fused and sequential paths leave the caller's state and output buffers intact on failure. Added regression tests in C++, Python and Julia.
- Include the MIT licence with the native SDK, source distribution and Python wheels. Use a self-contained description on PyPI.
- Add checks for installed C and C++ consumers, cross-language trajectory replay, native sanitizers and package contents. The [release workflow](docs/releasing.md) builds and tests distributions on request.

## 0.2.0a1 · Research prototype

- Added a C++17 damping kernel and reusable layers of local Kraus operators. The C ABI, Python extension and Julia package share the implementation.
- Recorded [benchmarks](benchmarks/README.md) for dense states and optional matrix product state adapters. Timings in the README refer to this version.
