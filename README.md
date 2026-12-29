# KrausFlow

**KrausFlow is a C++17 module for sampling quantum noise on dense state vectors.** Pass a normalized complex state, a set of 2×2 Kraus operators for each qubit and one random draw per site. The module samples one trajectory, updates the state in place and returns the outcomes. Your simulator owns the circuit, memory and random stream.

C ABI · Python and Julia bindings · 1–18 qubits per dense call · Research alpha 0.2.0a2 · [MIT](LICENSE)

[C++ quick start](#quick-start) · [Algorithm](#how-the-dense-kernel-works) · [Python and Julia](#python-and-julia) · [Benchmarks](benchmarks/README.md) · [Prior art](docs/prior-art.md) · [Build and test](docs/build.md) · [Contributing](CONTRIBUTING.md)

![Damping timings across four sizes for Python, NumPy and KrausFlow](benchmarks/figures/languages.png)

On one Apple Silicon machine, the same 18-qubit damping algorithm took **126.73 ms in Python, 1.71 ms in NumPy and 0.74 ms through the C++ extension**. All three received identical states and random draws. The paired median gain over vectorized NumPy was **2.27×**. [Raw data and methodology](benchmarks/README.md#same-algorithm-different-implementations)

## Quick start

The dedicated damping kernel takes one loss probability per qubit. For this Bell pair, bit 0 jumps and bit 1 stays excited.

```cpp
#include <krausflow/damping.hpp>
#include <cmath>
#include <complex>
#include <iostream>
#include <vector>

int main() {
    const double a = std::sqrt(0.5);
    std::vector<std::complex<double>> psi{a, 0., 0., a};
    const std::vector<double> losses{0.4, 0.5};
    const std::vector<double> draws{0.1, 0.75};

    const auto jumps = krausflow::damp_sites(psi, losses, draws);
    std::cout << "Jump mask " << jumps << ", amplitude at |10> " << psi[2] << '\n';
}
```

Save the example as `bell.cpp` in the checkout root and run it with a C++17 compiler on macOS or Linux.

```sh
c++ -std=c++17 -O3 -Iinclude bell.cpp src/damping.cpp -o bell
./bell
```

The jump mask is `1` and the final state is |10⟩. Bit 0 is the least significant bit. For a reusable library, [build the CMake target](docs/build.md#c-and-c) and link `KrausFlow::krausflow`. For custom channels, [construct a C++ KrausLayer](examples/layer.cpp) once and call `apply` with fresh uniforms for each trajectory.

## How the dense kernel works

A direct implementation revisits the complex state for each noisy qubit. The [damping kernel](src/damping.cpp) separates sampling from the final state update.

1. **Compute populations.** Read the complex amplitudes once and store their squared magnitudes in a real array.
2. **Sample and shrink.** Multiply the current excited fraction by the loss probability. Condition on the draw and collapse each ground/excited pair to one weight. The remaining array halves with each bit, preserving correlations between outcomes.
3. **Apply the trajectory.** Reuse the array for normalization and attenuation factors. One forward pass moves surviving amplitudes to their destinations and clears the rest.

For $N=2^n$ amplitudes, the input lengths of the contractions sum to $N+N/2+\cdots+2=2N-2$ entries. The complete damping layer takes **$O(N)$ work and $O(N)$ scratch space**. At 18 qubits the state occupies 4 MiB and the temporary array 2 MiB. [Derivation and worked Bell pair](docs/algorithm.md)

## Python and Julia

The [Python extension](src/python.cpp) and [Julia wrapper](src/KrausFlow.jl) use the same C++ implementation. See the [Julia quick start](docs/build.md#julia) and [general layer example](examples/layer.jl).

From a local checkout with Python 3.10+ and a C++17 compiler, run `python -m pip install .`.

```python
import numpy as np
from krausflow import KrausLayer

# Reset bit 0, then flip the phase of bit 1 with probability 0.2.
reset = [np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]])]
phase = [np.sqrt(0.8) * np.eye(2), np.sqrt(0.2) * np.diag([1, -1])]
layer = KrausLayer([reset, phase])

psi = np.array([1, 0, 0, 1j]) / np.sqrt(2)
outcomes, path = layer.apply(psi, np.array([0.7, 0.9]))
assert outcomes == (1, 1) and path == "fused"
np.testing.assert_allclose(psi, [0, 0, -1j, 0])
```

The supplied uniforms force a reproducible trajectory. In a simulation, reuse the layer and pass `rng.random(n)` from your own generator. Outcome indices start at zero in each local set. Bit 0 is the least significant bit. Use a singleton identity set for any spectator.

### Amplitude damping from measured lifetimes

The dedicated kernel returns a jump bit mask. A zero probability protects a site. Here the middle qubit has an infinite lifetime.

```python
import numpy as np
from krausflow import damp_sites

psi = np.zeros(8, dtype=np.complex128)
psi[7] = 1
losses = -np.expm1(-8.0 / np.array([35.0, np.inf, 80.0]))  # all times in µs
mask = damp_sites(psi, losses, np.array([0.1, 0.0, 0.9]))
assert mask == 1 and np.isclose(psi[6], 1)
```

Use `damp(psi, loss, draws, reference=bit)` for a common loss with one protected reference. Only that compact overload omits the reference draw. The [full contract](docs/algorithm.md#contracts-and-limits) covers basis order, validation and trajectory replay.

## Which channels benefit?

| Input | Execution | Work per layer |
|---|---|---|
| Independent zero-temperature relaxation | Dedicated jump mask and real attenuation | $O(N)$ |
| Diagonal or anti-diagonal local operators, including reset, generalized amplitude damping and Pauli mixtures | Fused conditional sampling and complex XOR update | $O(N+R)$ |
| Arbitrary local 2×2 Kraus sets, including weak X measurements and rotated bases | Sequential complex matrix applications | $O(NR)$ worst case |

$N=2^n$ is the number of amplitudes and $R$ is the total number of local matrices. Sets may have different numbers of outcomes. All local sets must be trace preserving. A single matrix outside the fused class selects the general path for the layer.

![Four quantum channels at 18 qubits](benchmarks/figures/channels.png)

The [general C++ kernel](src/kraus.cpp) can fuse a layer when the outcome probabilities depend only on populations and each surviving amplitude has a unique destination. For diagonal and anti-diagonal matrices it combines the bit flips into a single XOR mask and retains complex phases.

The state can be entangled. The supplied channels must be independent across sites. Multi-qubit Kraus matrices, driving during an interval and simultaneous coupling to a memory bath are outside this model. The library samples a specified unraveling. It does not integrate stochastic differential equations.

## Where does the speed come from?

![Active-site crossover in C++ and the separate comparison against Qulacs](benchmarks/figures/fusion.png)

At 18 qubits with 16 active sites, combining the layer gave a **5.08×** paired speedup over a specialized sequential C++ implementation. That implementation won for one and two active qubits. A separate comparison against a prebuilt Qulacs 0.6.14 circuit gave **37.68×** for this particular damping layer. Both sides ran native code. This figure measures one operation and excludes the rest of the circuit.

## How does it compare with prior work?

![KrausFlow, a dense auxiliary sampler, and the USTC sparse sampler as support varies](benchmarks/figures/sparsity.png)

The USTC sparse sampler won on sparsely occupied states. A dense implementation of the auxiliary draw from [Chen et al., Theorem 3](https://arxiv.org/pdf/2609.34935#page=6) also beat the contraction on our uniform-loss dense cases. Both dense methods scale linearly in state length. KrausFlow offers a fixed per-site draw convention, unequal local channels and replay against sequential sampling. [Source-level comparison and novelty assessment](docs/prior-art.md)

## Integrate with a host

| Host | Working example |
|---|---|
| C | [Direct ABI caller](examples/abi.c) |
| C++ | [Reusable Kraus layer](examples/layer.cpp) · [T₁ interval](examples/idle.cpp) · [CMake target](examples/CMakeLists.txt) |
| Julia | [General layer](examples/layer.jl) · [Bell pair](examples/bell.jl) |
| Python | [Thermal relaxation and three Pauli outcomes](examples/thermal.py) |
| Bloqade | [Export a PyQrack Bell state](examples/bloqade_bell.py) |
| Deltakit | [Convert sampled measurements to detector records](examples/deltakit_memory.py) |
| QuTiP | [Heterodyne diffusion followed by an independent idle](examples/qutip_qsd.py) |
| correlated-hops | [Relax final roots after bath disconnection](examples/correlated_hops_readout.py) |

[Build instructions and optional dependencies](docs/build.md) · [Validation suite](tests) · [Raw measurements](benchmarks/results)

## Status

Research alpha. The benchmark records describe version 0.2.0a1 on one macOS arm64 host. See the [changelog](CHANGELOG.md) for numerical safeguards added since those runs. Validate your channel and workload before relying on the results.

## Optional tensor-network examples

The same C++ library can update the orthogonality center of a matrix product state (MPS). On conventional one-qubit tensors, most of the sweep time went into moving that center. The adapters are optional and the core library has no tensor-network dependencies.

<details>
<summary>Julia · ITensor integration and two timing plots</summary>

The [Julia adapter](examples/itensor.jl) supports damping and general single-qubit Kraus sets. Each center, including its links, can hold up to 262,144 complex amplitudes. [Setup](docs/build.md#itensor-matrix-product-states) · [Derivation](docs/algorithm.md#4-how-does-a-tensor-network-change-the-calculation) · [Measurements](benchmarks/README.md#itensor-mps-sweeps)

For 48 qubits and bond dimensions 4–128, the paired speedup over direct Julia was 0.96–1.01× on ordinary one-site tensors. Center moves took 83–97% of a typical sweep.

![ITensor sweep times and time spent moving the center](benchmarks/figures/itensor.png)

At eight qubits per tensor and bond dimension 16, the local call gained 1.86× over direct Julia. The complete sweep gained 1.09× and still took 11.10 ms, compared with 3.94 ms for the one-qubit layout. Grouping and splitting were excluded.

![Local and whole-sweep gains with grouped ITensor sites](benchmarks/figures/itensor-blocks.png)

</details>

<details>
<summary>Python · quimb integration and two timing plots</summary>

The [quimb example](examples/quimb_mps.py) handles amplitude damping. [Setup](docs/build.md#python-matrix-product-states) · [Measurements](benchmarks/README.md#python-mps-sweeps-with-quimb)

On the same 18-qubit input, dense KrausFlow took 1.09 ms, quimb with direct NumPy took 1.67 ms and quimb with KrausFlow took 1.60 ms. These inputs were prepared separately from the dense benchmark above. At 48 qubits the one-site MPS speedup over direct NumPy was 0.99–1.07×.

![Dense and quimb timings through 18 qubits and one-site results at 48 qubits](benchmarks/figures/quimb.png)

With three physical qubits already grouped per tensor and bond dimension 16, the 48-qubit sweep took 2.24 ms. That gave a 1.34× gain over sequential NumPy and 1.42× over the same fused algorithm in NumPy. Grouping and splitting were excluded.

![Python sweep times and speedups within quimb and ITensor](benchmarks/figures/quimb-blocks.png)

</details>
