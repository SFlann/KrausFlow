# What is original in KrausFlow?

**Review date · 28 December 2026**

The claim supported by the current evidence is a compact dense implementation of exact joint trajectory sampling for local weighted partial permutations. The underlying probability identity, single-normalization damping layer and operator class have clear precedents. **There is insufficient evidence for a first-of-its-kind algorithm claim.** In particular, a prior construction already gives linear work for dense amplitude damping.

## The closest result

Chen, Tan, Zhang, Wang, Wang and Guo, [Classical simulation of amplitude-damped bucket-brigade quantum random access memories via predictable branch evolution](https://arxiv.org/abs/2609.34935), submitted 28 September 2026, give an exact joint damping sampler in [Section IV D, Theorem 3](https://arxiv.org/pdf/2609.34935#page=6). Their construction uses a set of candidate sites and an auxiliary draw from the computational-basis probabilities. Only excited candidates jump. They apply the resulting product Kraus operator to the coherent state and normalize once.

KrausFlow eliminates the auxiliary variable by marginalizing one low bit at a time. It samples $j_q$ from $P(j_q\mid j_0,\ldots,j_{q-1})$ with a fixed site-local uniform. For amplitude damping the two factorizations give exactly the same joint law,

$$
P(J)=\sum_{x:J\subseteq X(x)}|\psi_x|^2
       \prod_{q\in J}p_q\prod_{q\in X(x)\setminus J}(1-p_q),
$$

where $X(x)$ is the set of excited bits. The joint draw is generally different for a shared random seed. Both methods preserve coherence in the selected trajectory. The generalization to unequal $p_q$ follows directly from independent candidate inclusion. This extension is a derivation here, while the pinned upstream layer accepts one common strength.

There is a broader equivalence too. For diagonal effects, the same latent-basis draw followed by a per-site categorical draw with probabilities $(K_r^\dagger K_r)_{x_q,x_q}$ works for any number of outcomes. For the partial-permutation subclass the same XOR product update can follow either sampler. Thus support for unequal lifetimes or multiple outcomes alone does not establish novelty. See the [derivation](algorithm.md).

## What the two implementations actually do

The [upstream documentation](https://iai-ustc-quantum.github.io/QRAM-Simulator/en/paper/joint_damping.html) and the code distinguish the abstract sampler from the sparse data structure. The reviewed commit is [5846296](https://github.com/IAI-USTC-Quantum/QRAM-Simulator/tree/5846296f98abab2cfd758000f8413493aed1a9d4).

- [Candidate masks](https://github.com/IAI-USTC-Quantum/QRAM-Simulator/blob/5846296f98abab2cfd758000f8413493aed1a9d4/QRAM/src/qram_circuit_qubit.cpp#L460-L510) sort candidates, merge coherent duplicates, intersect stored excitations with candidates by binary search and accumulate a sorted map of mask weights. Implicit predictable groups contribute via a reference group.
- [Branch merging](https://github.com/IAI-USTC-Quantum/QRAM-Simulator/blob/5846296f98abab2cfd758000f8413493aed1a9d4/QRAM/src/qram_branch_qubit.cpp#L418-L437) sorts the represented states, combines duplicates and drops negligible amplitudes. This can dominate when a dense state is imported into sparse containers.
- [Applying and sampling](https://github.com/IAI-USTC-Quantum/QRAM-Simulator/blob/5846296f98abab2cfd758000f8413493aed1a9d4/QRAM/src/qram_circuit_qubit.cpp#L512-L579) skips the histogram if no candidate was drawn. Otherwise it samples a mask, filters states, erases jumps, attenuates by surviving excitation count and rescales. Empty candidates still require the no-jump update.
- The upstream [independent density-matrix test](https://github.com/IAI-USTC-Quantum/QRAM-Simulator/blob/5846296f98abab2cfd758000f8413493aed1a9d4/Experiments/QRAM/QubitPaper/JointDampingTest.cpp) passed locally for 80 cases. Its reported maximum matrix error was $4.44\times10^{-16}$. Our [external harness](../benchmarks/ustc.cpp) calls the actual layer and independently verifies every timed output against the selected product map.

### Complexity of one layer

Let $N=2^n$ be the dense length, $R$ the total number of local Kraus matrices, $S$ the number of stored basis entries in one explicit sparse column, $d$ the largest stored excitation count, $c$ the number of candidates, and $h$ the number of distinct candidate masks. The following comparisons exclude initial state construction.

| Method | Dominant work | Additional storage |
|---|---|---|
| Direct specialized per-qubit damping | $O(mN)$ for $m$ active sites | Constant beyond the state |
| KrausFlow contraction | $O(N+R)$ | $N$ real weights plus small factor tables |
| Dense auxiliary sampling for uniform damping | $O(N+n)$ with a word-sized mask and constant-time popcount | $O(n)$ powers and candidates |
| USTC sparse, empty candidate set | Linear scan of stored entries and normalization for the tested column | No histogram |
| USTC sparse, nonempty candidates | Merge and sort plus candidate lookup, histogram insertion, filtering and normalization | Stored sparse state plus $O(c+h(1+c))$ temporary mask storage |

For a single column the nonempty path sorts $S$ entries with $O(S\log S)$ comparisons. Comparisons can inspect up to $O(1+d)$ elements. Lookup costs at most $O(Sd\log(1+c))$ plus $O(c\log c)$ for sorting candidates. Map insertion involves $O(S\log(1+h))$ comparisons of vectors of length at most $c$, with $h\le\min(S,2^c)$. Filtering costs up to $O(S(d+|J|))$ for inclusion checks plus the container's erasure costs. These are source-level operation counts, not a complexity theorem for a whole QRAM query. The full simulator also uses routing and predictable-branch reconstruction. Section V of the paper analyzes that separate task.

The [measurements](../benchmarks/README.md) reflect all three regimes. USTC's sparse representation wins on very sparse states. Importing dense states into that representation is expensive even with import excluded from timing. A direct dense implementation of the paper's auxiliary draw beat KrausFlow on the equal-loss full-support fixture. Both dense algorithms have linear work. A fixed order of conditional uniforms is useful for exact trajectory replay against a site-wise simulator.

## Other approaches checked

| Primary source | Relevant overlap and distinction |
|---|---|
| [Yu et al., 2016](https://arxiv.org/pdf/1603.01124#page=3) | Strictly incoherent Kraus representations use at most one nonzero entry in each row and column. This is exactly the structure behind the qubit fast path. An individual channel may admit several different representations. |
| [Ferris and Vidal, 2012, Section IV](https://arxiv.org/pdf/1201.3974#page=5) | Exact sampling by successive conditional single-site distributions is established in tensor networks. Their representation and cost model differ from a dense shrinking population array. |
| [qsim paper, Section III](https://arxiv.org/abs/2111.02396) and [source at 1af7960](https://github.com/quantumlib/qsim/blob/1af7960170a950f11b989d43dcb71f22466a6dc5/lib/qtrajectory.h#L317-L377) | Probability lower bounds let the simulator defer known operations and compute residual probabilities when needed. Its [damping definitions](https://github.com/quantumlib/qsim/blob/1af7960170a950f11b989d43dcb71f22466a6dc5/lib/channels_cirq.h#L217-L311) cover ordinary and generalized damping. |
| [Patti et al., 2025](https://arxiv.org/abs/2504.16297) | Pre-trajectory sampling and batched execution amortize repeated trajectories and specialize unitary mixtures. A Pauli channel is an especially favorable case for such a simulator since its outcome probabilities are state independent. |
| [Trajectree, 2026](https://arxiv.org/pdf/2610.24160#page=3) | Reuses shared prefixes across trajectories. KrausFlow contracts one layer within one trajectory. These optimizations can coexist. |
| [Qulacs 0.6.14 factory](https://github.com/qulacs/qulacs/blob/v0.6.14/src/cppsim/gate_factory.cpp#L488-L502) and [CPTP loop](https://github.com/qulacs/qulacs/blob/v0.6.14/src/cppsim/gate_general.hpp#L406-L432) | The tested circuit builds a pair of dense local matrices and uses a generic temporary state, candidate application, norm check and normalization at each active site. Qulacs already uses native code. |
| [Qiskit Aer state vector](https://github.com/Qiskit/qiskit-aer/blob/main/src/simulators/statevector/statevector_state.hpp#L1038-L1085) | The generic Kraus method evaluates candidate norms and can infer the last probability by completeness. |
| [Cirq state vector](https://github.com/quantumlib/Cirq/blob/main/cirq-core/cirq/sim/state_vector_simulation_state.py) | The channel path applies candidate tensors into a buffer and samples by their weights. A separate mixture path handles state-independent choices. |

## Scope of the search

The review covered arXiv and publisher papers, upstream technical documentation, and the named CPU source paths. Search terms included *joint amplitude damping sampling*, *trajectory gate fusion*, *conditional product POVM sampling*, *strictly incoherent Kraus operators*, *state-vector noise batching*, *delayed inner products* and *partial-permutation channels*. Qulacs, qsim and QRAM-Simulator are versioned above. Aer and Cirq links refer to the main-branch source reviewed on the review date. Only Qulacs and QRAM-Simulator were timed as external simulators.

I did not find the exact combination of a shrinking dense conditional array, one uniform per bit, and split-table XOR updates for heterogeneous local outcomes in the inspected paths. The individual ingredients are known, and other dense implementations may exist under different names. This review does not establish priority. A defensible description is **a reproducible C++ implementation and comparison of two exact joint-sampling strategies**, with a general local fallback and a precisely specified replay convention.
