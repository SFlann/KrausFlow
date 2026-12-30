# Benchmark notebook

We measured KrausFlow 0.2.0a2 on 30 December 2026 using one macOS 26.6.2 arm64 host. Apple Clang 21, CPython 3.12.10, NumPy 2.2.6, Julia 1.12.6 and Qulacs 0.6.14 were used. OpenMP, Qulacs, OpenBLAS and Accelerate thread limits were set to one. The standalone layer tests omit setup, copies of the starting state, assertions, measurement, decoding and circuit construction.

**Read ratios as paired medians.** For every timed pair divide the baseline time by the KrausFlow time, then take the median of those ratios. Each displayed duration is a separate median. Dividing rounded durations can give a different answer. These are local observations on synthetic states. The plots make no claim about entire simulators or cross-machine speed.

## Same algorithm, different implementations

[Source](reference.py) · [Driver](languages.py) · [Raw times in µs](results/languages.json)

At each width, all four implementations start from the same normalized dense complex input and receive the same precomputed draws. The scalar Python version uses lists or a buffer view. The two vectorized versions differ only in the way they compute squared complex magnitudes. **NumPy abs²** uses `np.abs(z)**2`. **NumPy Re² + Im²** uses `z.real**2 + z.imag**2`, avoiding a magnitude calculation. This choice affects initial populations on fused paths and every candidate norm on the sequential path.

Python, both NumPy versions and the C++ extension implement the same shrinking population table for damping, split products for the other fused channels and phase-sensitive matrix application for weak X. Their allocations and loop strategies differ. NumPy gathers surviving amplitudes on jumps, while C++ moves them in place. Native checks and the Python binding are timed. Input copies, random generation and channel construction are excluded.

After one warm-up batch we measure 48 matched batches per size for damping and 12 per size for each other workload. A four-batch cycle balances each method's timing position and immediate predecessor within batches. The batch sizes are 64, 16, 3 and 1 at 6, 10, 14 and 18 qubits. At 18 qubits, 3 of 48 damping trajectories had a jump, so the timing mostly describes the no-jump path. We compare every outcome and complex amplitude after each batch. The maximum discrepancy across the four workloads was below $2.3\times10^{-16}$.

| 18-qubit workload | Python, ms | NumPy abs², ms | NumPy Re² + Im², ms | C++ via Python, ms | vs. Python | vs. abs² | vs. Re² + Im² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Damping | 124.743 | 1.624 | 1.227 | 0.740 | 170.29× | 2.19× | 1.62× |
| Thermal | 95.151 | 2.440 | 2.025 | 1.133 | 83.56× | 2.16× | 1.79× |
| Pauli | 95.992 | 2.562 | 2.143 | 1.134 | 85.79× | 2.20× | 1.89× |
| Weak X | 2888.245 | 105.502 | 86.649 | 30.933 | 92.00× | 3.19× | 2.72× |

The damping profile is $[1-\exp(-0.15\cdot0.05)]$ times a linear ramp from 0.5 to 1.5, with bits 1 and $n/2$ protected. Thermal relaxation has four Kraus operators per site, equilibrium ground population 0.7 and loss ramping from 0.08 to 0.35. Pauli probabilities in I, X, Y, Z order are 0.79, 0.05, 0.07 and 0.09. The weak measurement has $K_\pm=(\sqrt{0.8}I\pm\sqrt{0.2}X)/\sqrt{2}$. Only this last workload requires the general sequential path.

![Damping in Python, two NumPy baselines and C++](figures/languages.png)
![Times for four different channels](figures/channels.png)

## What did fusion buy?

[Direct C++ baseline](sequential.cpp) · [Raw pairs](results/sequential.json)

The specialized C++ baseline reads the excited half of the vector, then applies the selected update and normalizes in one pass per active site. It assumes valid inputs and needs no scratch vector. The production kernel includes validation and allocation. Both use the same compiler, state and uniforms. We fixed the width at 18, varied the active subset, warmed up twice and timed 12 alternating pairs of four states. All 240 timed trajectories agreed. Paired speedups in order of 1, 2, 4, 8 and 16 active sites were 0.46×, 0.82×, 1.57×, 2.69× and 5.20×. This crossover is workload dependent.

## Qulacs

[Damping driver](qulacs_comparison.py) · [Per-site data](results/qulacs.json) · [Uniform data](results/uniform.json) · [Additional channels](channels.py) · [Channel data](results/channels.json)

A single prebuilt Qulacs circuit applies one local noise gate per active site. Each implementation receives one Python call per layer. Timers include random generation with independent streams. We warm up once and alternate the order of ten paired batches. The matched-algorithm experiment above excludes RNG, so absolute times in the two experiments can differ.

| 18 qubits | Paired speedup over the specified Qulacs circuit |
|---|---:|
| Per-site damping, 16 active | 37.38× |
| Uniform damping, 17 active | 36.72× |
| Thermal relaxation, 18 active | 37.74× |
| Pauli mixture, 18 active | 33.67× |
| Weak X measurement, 18 active | 1.42× |

The first two use `AmplitudeDampingNoise`. The other three use generic `CPTP` gates built from the exact same local matrices as KrausFlow. This is an operator-for-operator comparison. A simulator can implement a Pauli mixture much more cheaply by preselecting a unitary. Generic Qulacs CPTP gates own their RNG and this binding has no seed setter for those gates. Their individual trajectories vary across reruns. The specialized damping circuit uses seeded gates.

For damping, bisection locates native branch boundaries and reconstructs the six-site density matrix, with error below $1.6\times10^{-16}$. We also replay Qulacs-selected trajectories at all four widths. For the other models, dense three-site products give the exact branch weights. We force each corresponding conditional interval in the native sampler and compare the weighted projector sum to Qulacs density evolution. Maximum entry error was below $1.7\times10^{-16}$. The separate [test suite](../tests/test_kraus.py) probes both sides of the conditional tree, arbitrary complex operators, differing local counts, zero branches, validation and replay.

![Direct C++ and prebuilt Qulacs circuits](figures/fusion.png)

## Sparse QRAM versus dense trajectories

[Harness](ustc.cpp) · [Build script](support/ustc.sh) · [Raw samples](results/ustc.json) · [Source analysis](../docs/prior-art.md)

We ran the pinned USTC `QRAMCircuit::run_damping_layer` on one explicit coherent column of a 3-address-bit tree with 14 physical tree qubits. Each support size uses the same normalized random complex vector in all three implementations. Every input includes the all-ones word. Candidate bits are drawn independently at the indicated common loss. USTC and the dense auxiliary variant see the same candidate set but use distinct auxiliary draws. KrausFlow uses the same site uniforms as conditional draws. Their samplers have different couplings, so masks need not coincide.

We rotate the call order, discard three warm-ups and keep 48 layer times per point. Preparing the representations, copying inputs and drawing candidates are outside timing. USTC draws its auxiliary uniform internally on nonempty candidates. The dense variant receives a precomputed auxiliary uniform and candidate bitmask. The auxiliary control uses the paper's latent configuration, popcount attenuation and one normalization. It assumes validated common-loss inputs. It does not use the upstream sparse code. These are kernel timings with different input contracts. Sparse import, full QRAM routing, branch prediction, memory loading and output conversion are excluded.

The union of output support reveals all jumped bits because the all-ones source survives every allowed conditional outcome for these losses. Applying that mask independently using local maps reproduced every timed output within $8\times10^{-16}$ per amplitude. The upstream exhaustive regression separately checks probabilities. The build script adjusts one unrelated random-memory helper signature for macOS integer types in a temporary copy. It leaves the upstream damping and sparse data structures unchanged.

| Occupied states | Loss | KrausFlow µs | Dense auxiliary µs | USTC median µs | USTC mean µs |
|---:|---:|---:|---:|---:|---:|
| 4 | 1% | 47.88 | 24.79 | 0.42 | 0.96 |
| 16,384 | 1% | 49.81 | 26.02 | 174.85 | 2561.98 |
| 4 | 25% | 50.40 | 25.48 | 3.48 | 4.97 |
| 16,384 | 25% | 53.88 | 28.83 | 29673.92 | 29129.60 |

At 1% loss the theoretical probability of no candidate is $0.99^{14}\approx 0.869$. At full support, only four of 48 timed layers had candidates. The sparse median largely measures the cheaper no-candidate path. Its mean is sensitive to those few expensive layers. Use these samples to understand the mechanism. Estimating tail latency precisely would require many more trials.

![Sparse and dense joint sampling](figures/sparsity.png)

## Reproduce locally

From the repository root with a C++17 compiler, install `python -m pip install '.[benchmark,test]'` into a virtual environment. These commands regenerate the checked-in measurements, so use a disposable checkout to retain the original record.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 QULACS_NUM_THREADS=1
mkdir -p build benchmarks/results
python -m pytest -q benchmarks/test_languages.py
python benchmarks/languages.py
python benchmarks/qulacs_comparison.py --per-site --output benchmarks/results/qulacs.json
python benchmarks/qulacs_comparison.py --output benchmarks/results/uniform.json
python benchmarks/channels.py
c++ -std=c++17 -O3 -Iinclude src/damping.cpp benchmarks/sequential.cpp -o build/sequential
./build/sequential > build/sequential.dat
python benchmarks/record.py sequential build/sequential.dat
python benchmarks/plot.py
```

To repeat the optional USTC comparison, obtain the [upstream source](https://github.com/IAI-USTC-Quantum/QRAM-Simulator/tree/5846296f98abab2cfd758000f8413493aed1a9d4) at the indicated commit. The helper uses a temporary archive and expects OpenMP. Set `LIBOMP_PREFIX` on macOS if needed.

```sh
bash benchmarks/support/ustc.sh /path/to/QRAM-Simulator > build/ustc.dat
python benchmarks/record.py ustc build/ustc.dat
python benchmarks/plot.py
```

The figures read the JSON files directly. The timing descriptions and tables are the dated reference run. On a new host, refresh the prose separately.

---

**Optional tensor-network experiments**

## ITensor MPS sweeps

[Adapter](../examples/itensor.jl) · [Benchmark](itensor/run.jl) · [Correctness tests](itensor/test.jl) · [Raw timings](results/itensor.json) · [GC control](results/itensor-gc-control.json)

We used Julia 1.12.6, ITensors.jl 0.9.32 and ITensorMPS.jl 0.4.2 with one Julia thread and one BLAS thread. Each input is a normalized 48-qubit random complex MPS, initially centered on the first qubit. We used one state per bond dimension, seeded with 27128 + χ. The damping probabilities increase linearly from 0.04 to 0.24. Each trial uses a fresh column from the same precomputed array of uniforms (seed 27128) for all three paths.

- **ITensor gates** prebuilds two local Kraus tensors for each physical site. It contracts the jump candidate, tests its squared norm and normalizes the selected tensor. A no-jump requires a second contraction.
- **Direct Julia** packs the center into a complex vector. A specialized loop sums the excited population, samples the branch and updates the amplitudes in place for each active bit. It assumes normalized inputs.
- **KrausFlow** uses the identical packing and calls the existing Julia binding to the C++ damping kernel. This includes native validation and scratch allocation. Both packed paths leave the link labels untouched.

All three paths move the center with `orthogonalize!` and return a normalized MPS with the center at the last tensor. No bond cutoff is set. At χ = 16, we also contract neighboring sites of that same initial MPS into fixed groups before timing. This preserves the state and leaves one physical index per qubit. The full chain never becomes a dense vector. The largest packed center in these runs had 65,536 entries.

**Timing boundary.** One sweep includes the center moves, local sampling, normalization, result flags and any array conversions. Initial preparation, grouping, copying a fresh input, building gates, generating uniforms, validation of outputs and any later splitting or return to site 1 are outside the clock. The local times sum calls across the sweep on already packed buffers, including the small overhead of reading a clock at each tensor. The raw records also retain Julia allocation counts in bytes and GC time. Julia's counter excludes C++ allocations.

At each layout we discard three warm-ups and rotate the order for 21 matched trials. The first figure reports the median fraction of sweep time spent moving the center and the median fraction in the C++ call, with the balance shaded. The second shows paired median ratios and their interquartile ranges. The table reports full-sweep medians in milliseconds. The final column isolates the local update on the same buffers.

| Bond χ | Qubits per tensor | Gates, ms | Julia, ms | C++, ms | Gates / C++ | Julia / C++ | Local Julia / C++ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 2.522 | 2.726 | 2.530 | 0.96× | 1.03× | 0.39× |
| 8 | 1 | 3.506 | 3.902 | 3.316 | 0.94× | 1.01× | 0.40× |
| 16 | 1 | 4.505 | 4.491 | 4.461 | 1.02× | 1.01× | 0.42× |
| 32 | 1 | 9.876 | 10.203 | 9.751 | 1.10× | 1.02× | 0.60× |
| 64 | 1 | 36.164 | 35.022 | 35.259 | 1.07× | 0.97× | 0.56× |
| 128 | 1 | 189.317 | 170.466 | 173.792 | 1.08× | 0.98× | 0.45× |
| 16 | 2 | 3.290 | 2.610 | 2.663 | 1.21× | 1.00× | 0.78× |
| 16 | 3 | 4.535 | 3.073 | 2.887 | 1.56× | 1.04× | 0.94× |
| 16 | 4 | 6.249 | 3.535 | 3.440 | 2.01× | 1.06× | 1.06× |
| 16 | 6 | 15.993 | 5.886 | 5.416 | 2.82× | 1.10× | 1.51× |
| 16 | 8 | 43.893 | 13.068 | 12.294 | 3.72× | 1.10× | 1.86× |

At χ = 16, the local C++ call overtook the Julia loop at four physical qubits per tensor. At this bond dimension the fastest observed KrausFlow sweep used two qubits per tensor. Fewer center moves helped even though the local loop was still faster in Julia. Results for nearby layouts overlap. Conversion cost and the rest of an application could change this ordering.

**Sensitivity to garbage collection.** The figures retain all trials, including GC pauses. We repeated the entire experiment with Julia collection deferred during each sweep and restored immediately afterwards. At eight qubits per tensor, the local and full-sweep ratios against direct Julia were 1.86× and 1.08× in the control, compared with 1.86× and 1.10× in the main run. On one-qubit tensors the control gave 0.97–1.06× for the full sweep. Small differences between individual timings are weak evidence for preferring a kernel.

**Checks.** Each run has 231 matched trials, each with three implementations. All jump records agreed, including across widths at χ = 16. Contracting the MPS overlaps gave a maximum absolute deviation from one below 3.7 × 10⁻¹⁴, retaining complex phase. The corresponding error in squared norm was below 7.5 × 10⁻¹⁴. The tests separately compare small complex states with their dense amplitudes, check conditional Bell outcomes and exercise uneven link dimensions, repeated sweeps, Pauli mixtures and weak X measurements. Performance claims here cover damping only.

![Full sweep and time spent moving the center](figures/itensor.png)
![Already grouped sites and local versus sweep speedups](figures/itensor-blocks.png)

Reproduce from the repository root with Julia, CMake and a C++17 compiler. The first benchmark command writes the plotted series. The optional second command writes a separate control record. The control may use more memory during a sweep.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
julia --project=. deps/build.jl
julia --project=benchmarks/itensor -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --threads=1 --project=benchmarks/itensor benchmarks/itensor/test.jl
julia --startup-file=no --threads=1 --project=benchmarks/itensor benchmarks/itensor/run.jl
julia --startup-file=no --threads=1 --project=benchmarks/itensor benchmarks/itensor/run.jl --defer-gc
python benchmarks/plot.py
```

## Python MPS sweeps with quimb

[Adapter](../examples/quimb_mps.py) · [Timing driver](quimb_mps/run.py) · [ITensor export](quimb_mps/fixtures.jl) · [Tests](quimb_mps/test_quimb.py) · [Raw trials](results/quimb.json)

**What is timed?** One left-to-right amplitude-damping sweep on an open, normalized MPS with its center at the first site. Each method updates the state in place and returns the jump record. Every MPS path uses [quimb's center moves](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tn1d/core/index.html) without truncation. Timers include the moves, any buffer preparation, local updates and result flags. The input copy, initial canonicalization, grouping, random draws, checks, conversion between MPS and dense storage, splitting and moving back to the first site are excluded. The dense timer covers one call returning the native bit mask. We plot medians and paired ratios for 21 trials after three warm-ups, rotating method order. Python, Julia and the earlier dense benchmarks ran separately. Timings across different runs can reflect machine load and library differences.

There are three NumPy controls. The **one-site** control operates directly on the two physical slices of each quimb tensor. It is available only for one physical qubit per tensor. **Sequential** visits each active bit in a packed center, computing the excited population and applying the chosen branch in place. **Fused** runs the [NumPy implementation of the C++ algorithm](reference.py) with `z.real**2 + z.imag**2` on that same packed representation. Both packed controls and **KrausFlow** share the same adapter. It reuses writable, aligned complex128 memory where possible, puts the physical index last in C order, and zero-pads uneven link spaces. The benchmark measures the benefit of replacing an update in a quimb workflow. It does not measure a built-in quimb noise solver.

### Same state in two representations

For each size we generated an independent complex quimb MPS with requested bond dimension 16 and seed 27128 + n. We also formed its exact dense vector in little-endian order. All methods used a loss ramp from 0.04 to 0.24 and identical uniforms from NumPy seed 27128. The maximum amplitude error against the dense output across all 126 matched trials was below 6.8 × 10⁻¹⁶. The 18-qubit limit of the dense API prevents inferring a crossover from these data.

| Qubits | Dense C++, µs | quimb one-site NumPy, µs | quimb + C++, µs |
|---:|---:|---:|---:|
| 6 | 3.4 | 410.6 | 385.7 |
| 10 | 7.0 | 779.9 | 724.1 |
| 12 | 16.8 | 929.9 | 942.2 |
| 14 | 56.1 | 1,124.3 | 1,140.8 |
| 16 | 214.4 | 1,295.9 | 1,321.3 |
| 18 | 906.0 | 1,608.4 | 1,540.9 |

![Dense cost by size and paired quimb speedups for one-site tensors](figures/quimb.png)

### Replaying the 48-qubit ITensor experiment

The fixture exporter recreates the original complex tensors and random draws with the Julia environment above. Python reads each tensor in left-link, right-link, physical order, contracting adjacent tensors when needed. The first qubit in a group is the lowest physical bit. Every Python implementation produced the same jump records as ITensor on all 231 matched trials. Within Python we also checked the full complex overlaps against the sequential result and the squared norms. The largest absolute deviation from one was below 4.2 × 10⁻¹⁴. These contractions never construct a dense 48-qubit state. The raw file retains hashes of the fixtures and one-based jump indices to match the Julia log.

Durations are full-sweep medians in milliseconds. Each ratio divides the indicated NumPy time by the KrausFlow sweep time before taking the median. The first figure uses the one-site baseline. The grouped figure uses sequential NumPy on the same packed buffers at **every** width, including one. The right panel of the grouped figure also shows the corresponding Julia loop ratios from the separate ITensor run.

| Bond χ | Qubits per tensor | One-site | Sequential | Fused | C++ | vs. one-site | vs. sequential | vs. fused |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 4.196 | 5.333 | 6.305 | 4.119 | 1.14× | 1.29× | 1.52× |
| 8 | 1 | 5.386 | 5.276 | 7.566 | 4.436 | 1.13× | 1.18× | 1.60× |
| 16 | 1 | 5.137 | 5.081 | 7.436 | 4.853 | 1.03× | 1.10× | 1.53× |
| 32 | 1 | 9.891 | 9.126 | 12.176 | 9.720 | 1.03× | 0.96× | 1.30× |
| 64 | 1 | 44.652 | 44.300 | 49.075 | 44.268 | 1.00× | 1.03× | 1.09× |
| 128 | 1 | 243.083 | 242.520 | 252.109 | 242.443 | 0.99× | 1.00× | 1.03× |
| 16 | 2 | — | 3.256 | 3.941 | 2.680 | — | 1.21× | 1.48× |
| 16 | 3 | — | 3.229 | 3.462 | 2.399 | — | 1.37× | 1.46× |
| 16 | 4 | — | 4.733 | 4.264 | 3.457 | — | 1.36× | 1.25× |
| 16 | 6 | — | 9.405 | 7.453 | 6.183 | — | 1.52× | 1.17× |
| 16 | 8 | — | 24.536 | 16.569 | 14.992 | — | 1.61× | 1.11× |

![Grouped quimb sweeps and the paired gains within Python and Julia](figures/quimb-blocks.png)

### Reproduce the Python comparison

Run these commands from the repository root in a virtual environment. The recorded run used CPython 3.12.10, NumPy 2.2.6, SciPy 1.18.1 and quimb 1.14.0. The Python example and its tests run without Julia. Replaying the matched 48-qubit inputs requires the pinned ITensor environment. The files in `build/mps-inputs/` are temporary.

```sh
python -m pip install '.[test,benchmark]' 'quimb==1.14.0' 'numpy==2.2.6' 'scipy==1.18.1'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export NUMBA_NUM_THREADS=1 QUIMB_NUM_THREAD_WORKERS=1 NUMEXPR_NUM_THREADS=1
python -m pytest -q benchmarks/quimb_mps/test_quimb.py
julia --project=benchmarks/itensor -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --threads=1 --project=benchmarks/itensor benchmarks/quimb_mps/fixtures.jl
python benchmarks/quimb_mps/run.py
python benchmarks/plot.py
```
