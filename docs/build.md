# Build, test and embed

The C++ library has no runtime dependency on any quantum framework, Python or Julia. The Python extension embeds the same sources. Julia loads the shared C ABI.

For a single run of the native, Python and Julia checks on macOS or Linux, install the Python test extra and run `sh tools/check.sh` from the root. This assumes a single-configuration CMake generator and Julia on PATH.

## C++ and C

From the repository root, use CMake 3.18+ and a C++17 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/build/prefix"
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release
cmake -S examples -B build/consumer -DCMAKE_PREFIX_PATH="$PWD/build/prefix"
cmake --build build/consumer --config Release
ctest --test-dir build/consumer -C Release --output-on-failure
```

The second CTest run executes all four standalone consumers against the installed library. On Windows, add the installation's `bin` directory to `PATH` before running them. In PowerShell from the checkout root, use `$env:PATH = "$PWD\build\prefix\bin;$env:PATH"`. The native CI jobs run both test suites and all four consumers on Linux, macOS and Windows.

Use `find_package(KrausFlow CONFIG REQUIRED)` and `target_link_libraries(my_app PRIVATE KrausFlow::krausflow)`. For vendoring, replace the first line with `add_subdirectory(vendor/KrausFlow EXCLUDE_FROM_ALL)`. Standalone tests stay out of the parent project.

The [C++ interface](../include/krausflow/kraus.hpp) packs operator sets once. The [C header](../include/krausflow/damping.h) documents array lengths, interleaving, status codes and output parameters. Check `kf_abi_version() == 1`. Link C consumers against the installed shared library.

To run the native checks under Clang's address and undefined-behaviour sanitizers, use the following commands from the root.

```sh
mkdir -p build
for test in native layer; do
  c++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
    -fno-omit-frame-pointer -Iinclude src/damping.cpp src/kraus.cpp tests/$test.cpp -o build/check-$test
  ./build/check-$test
done
```

## Python

Use an isolated environment with Python 3.10 or later. Install a local wheel or build from source.

```sh
python -m pip install '.[test]'
python -m pytest -q tests
python examples/bell.py
python examples/thermal.py
```

To build the source archive and wheel locally, install `build` and run `python -m build`. The optional benchmark dependencies are in `.[benchmark]`. The [reproduction notes](../benchmarks/README.md) specify the timing scopes.

### Concurrency and buffer ownership

Each call runs on one CPU thread. On standard CPython, the extension holds the global interpreter lock (GIL) throughout `damp`, `damp_sites` and `KrausLayer.apply`. Python worker threads therefore serialize these calls in one interpreter. For independent trajectories, consider assigning batches to separate processes and measure the cost of transferring states. Each worker can construct its layer once and generate its own independent stream of draws.

Native callers may run independent calls concurrently. Scratch storage belongs to one call. Keep each writable state and output buffer exclusive until the call returns, including across views, and keep all read-only inputs stable. The GIL cannot protect memory that another native thread accesses. A C++ `KrausLayer` can be shared read-only across workers with separate states.

## Julia

Use Julia 1.10+ and build once locally or set `KRAUSFLOW_LIBRARY` to the installed shared library before starting Julia.

```sh
julia --project=. deps/build.jl
julia --project=. test/runtests.jl
julia --project=. examples/bell.jl
julia --project=. examples/layer.jl
python tests/cross_language.py
python tests/layer_parity.py
```

The last two commands compare the installed Python wheel with the Julia library. CI runs the binding tests and both comparisons on Julia 1.10 and 1.12. From a different Julia environment, use `Pkg.develop(path="/absolute/path/to/KrausFlow")`. The two bindings agree on zero-based outcome labels. Julia's first array entry still has index 1.

### ITensor matrix product states

Build the Julia library above, then use the optional environment from the repository root. The benchmark manifest records the tested Julia 1.12 environment. The core package has no ITensor dependency.

```sh
julia --project=benchmarks/itensor -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmarks/itensor examples/itensor.jl
julia --project=benchmarks/itensor benchmarks/itensor/test.jl
```

The [adapter](../examples/itensor.jl) accepts a normalized CPU MPS with dense qubit indices, one tensor per site by default. Pass the physical indices from left to right. `damp_sweep!` returns a vector of jump flags and `kraus_sweep!` returns zero-based outcome labels for arbitrary local sets. Both mutate the MPS and leave its center at the last tensor. As with any in-place sweep, a failure later in the chain can leave earlier tensors updated. Use a copy for rollback.

For example, in the same environment, this samples a three-outcome Pauli channel across 24 sites.

```julia
include("examples/itensor.jl")
using .ITensorKrausFlow, ITensors, ITensorMPS, LinearAlgebra, Random
rng = Xoshiro(123)
s = siteinds("Qubit", 24)
psi = random_mps(rng, ComplexF64, s; linkdims=8)
normalize!(psi)
ops = [sqrt(0.7) * [1 0; 0 1], sqrt(0.2) * [0 1; 1 0], sqrt(0.1) * [1 0; 0 -1]]
labels = kraus_sweep!(psi, s, fill(ops, 24), rand(rng, 24))
@assert norm(psi) ≈ 1
```

The [benchmark](../benchmarks/README.md#itensor-mps-sweeps) also tests a layout with several physical qubits per tensor. Use `group_sites(psi, b)` on an ordinary MPS centered at site 1, then pass `width=b` to the sweep. The width must divide the chain length. The result stays grouped. Each center, including both links, must fit in 262,144 complex amplitudes. Symmetry-conserving tensors and GPU storage are outside this example.

## Optional integrations

These are independent client examples with no upstream modifications. Installation of their dependencies is optional.

| Install extra | Command | Boundary |
|---|---|---|
| `.[bloqade]` | `python examples/bloqade_bell.py` | PyQrack exports a Bell state. Only the exported array is modified. |
| `.[deltakit]` | `python examples/deltakit_memory.py` | Three-bit basis-state memory with unequal lifetimes. Deltakit converts terminal Z records. Entangled inputs need a measurement sampler. |
| `.[qutip]` | `python examples/qutip_qsd.py` | Two disjoint intervals, first diffusive dephasing in QuTiP and then relaxation in KrausFlow. Check 2,048 trajectories against two successive master-equation solutions. |
| `.[correlated]` | `python examples/correlated_hops_readout.py` | Apply a terminal idle to normalized roots after bath disconnection. The hierarchy is never resumed. |

### Python matrix product states

The [quimb example](../examples/quimb_mps.py) is a Python-only caller of the installed extension. From the repository root, use the following commands in a virtual environment.

```sh
python -m pip install '.[test]' 'quimb==1.14.0'
python examples/quimb_mps.py
python -m pytest -q benchmarks/quimb_mps/test_quimb.py
```

`damp_mps(psi, losses, draws)` accepts an open CPU MPS with NumPy tensors. It normally moves the center to site zero and normalizes the state first. Pass `center_at_zero=True` only for an already normalized state in that gauge. Supply one loss and one uniform per physical qubit. The function mutates the state, returns a Boolean vector of jump flags and leaves the center at the last site. Use `psi.copy(deep=True)` to keep an independent initial state. For a grouped physical index of size `2**b`, use `width=b` with the first physical qubit in the least significant bit. Each center must fit 262,144 amplitudes including the links. This example implements amplitude damping. See the [matched benchmark](../benchmarks/README.md#python-mps-sweeps-with-quimb) for its timing boundaries.
