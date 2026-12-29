# When can a Kraus layer be fused?

A layer acts on $n$ qubits with a normalized dense input $\psi$ of length $N=2^n$. Site $q$ has matrices $K_{q,r}$ with $\sum_r K_{q,r}^\dagger K_{q,r}=I$. Each outcome label is local to its site. A vector of labels $j$ selects the product $K_j=\bigotimes_{q=n-1}^{0} K_{q,j_q}$. Its probability is $\lVert K_j\psi\rVert^2$. The returned trajectory is $K_j\psi/\lVert K_j\psi\rVert$.

Two different questions determine how much work is necessary.

## 1. Which information determines the outcome probabilities?

When every effect $E_{q,r}=K_{q,r}^\dagger K_{q,r}$ is diagonal, define $w_{q,r,b}=(E_{q,r})_{bb}$ for $b\in\lbrace 0,1\rbrace$. Then

$$
P(j)=\sum_x |\psi_x|^2 \prod_q w_{q,j_q,x_q}.
$$

This is also a classical latent-variable model. Sampling $x$ with probability $|\psi_x|^2$ and then drawing outcomes independently from columns $w_{q,:,x_q}$ samples the correct joint law. The original coherent input must survive this process. Measuring the simulated qubits in the computational basis would destroy phase information.

KrausFlow uses the chain rule on the same distribution. After resolving $q$ low bits, let $M_q(y)$ be the sum of the populations over those bits weighted by their selected outcomes, for each unresolved suffix $y$. Overall positive constants cancel. Initially $M_0(x)=|\psi_x|^2$. Write $g=\sum_y M_q(2y)$ and $e=\sum_y M_q(2y+1)$. Given the outcomes on the preceding bits, the probability of outcome $r$ on bit $q$ is

$$
P(j_q=r\mid j_0,\ldots,j_{q-1})=\frac{w_{q,r,0}g+w_{q,r,1}e}{g+e}.
$$

For the first bit there are no earlier outcomes to condition on. Use the supplied uniform draw to select an outcome in operator order. Then contract adjacent pairs in place.

$$
M_{q+1}(y)=w_{q,j_q,0}M_q(2y)+w_{q,j_q,1}M_q(2y+1).
$$

The recurrence follows by summing over the next low bit. Completeness sums every still-unresolved site to the identity. This proves the invariant by induction and keeps spatial correlations between outcomes. The table halves at each step. Its input lengths sum to $2N-2$. Computing one conditional CDF per site costs at most $R=\sum_q r_q$ additional terms, where $r_q$ counts the local operators.

### An example where the first outcome matters

Start from $(|00\rangle+|11\rangle)/\sqrt{2}$ with losses 0.4 and 0.5, low bit first. The initial weights are $(0.5,0,0,0.5)$. A first jump has probability 0.2. Conditioned on the jump the surviving weights are proportional to $(0,0.5)$, so the next jump probability is 0.5. Conditioned on no jump the weights are $(0.5,0.3)$, giving 0.1875. The two-jump probability is 0.1. Multiplying the initial marginal probabilities would give 0.05.

## 2. How expensive is the selected state update?

For a diagonal or anti-diagonal matrix, each input column has at most one nonzero output and distinct surviving columns map to distinct rows. This is the qubit case of a weighted partial permutation. Each selected operator contributes a flip bit and two complex coefficients $a_q(0),a_q(1)$. With combined flip mask $F$, the update is

$$
\psi'_{x\oplus F}=\frac{\psi_x\prod_q a_q(x_q)}{\sqrt{M_n(0)}}.
$$

The [general implementation](../src/kraus.cpp) divides both coefficients by their largest magnitude before updating both the weights and products. This common positive scale cancels. The final weight after this scaling is a normalization factor, not an absolute branch probability. The operator phases stay in the products.

The product factors split into two tables, one per half of the bit string. Each table doubles as bits enter. At most two tables of 512 complex doubles are needed for 18 bits. XOR is its own inverse, so the final pass handles each index pair once, reading both amplitudes before writing. A zero coefficient naturally drops a source. The [specialized damping implementation](../src/damping.cpp) uses a simpler forward scatter because all jumps clear bits. It reuses the contracted population buffer for its real attenuation table.

For the fused method the total cost is **$O(N+R)$ work** and **$O(N)$ scratch** in addition to operator storage. The input alone is exponential in qubit count. On a generic dense layer with different output amplitudes everywhere, writing the output already costs $\Omega(N)$.

## 3. When do we need the general path?

Diagonal effects suffice for sampling. They do not imply a cheap update. A Hadamard gate has effect $I$, but mixes two input columns. Even more directly, measuring in the X basis distinguishes $|+\rangle$ from $|-\rangle$, despite their identical computational populations. The effects in that example have off-diagonal entries.

KrausFlow selects the fused path only when **every supplied matrix** is diagonal or anti-diagonal. Structural zeros are checked exactly. A single other matrix dispatches the entire layer to a sequential path. This preserves one canonical order of random draws and handles labels that depend on coherence. For each candidate the sequential method evaluates the squared norm of the transformed amplitude pairs. It then applies and normalizes the selected operator on a private state. Its worst-case work is $O(NR)$ with $O(N)$ scratch. A local reduced-density calculation could reduce candidate-scoring costs in future versions. No such optimization is included in these timings.

The same quantum channel may admit different Kraus representations. A unitary change of representation can mix jump labels and change individual trajectories. The library never silently rewrites the user's operators to unlock a faster path.

## Contracts and limits

- Use 1–18 qubits, one nonempty set per bit and one independent uniform in $[0,1)$ per set. Identity sites use a singleton identity matrix. Independent local channels can have different operator counts. To place multiple stages on one site, make successive calls with fresh draws.
- Supply a writable, native-endian, contiguous complex128 state. Supply aligned, contiguous float64 draws disjoint from writable storage. The squared norm tolerance is $10^{-9}$. Local completeness is checked to $10^{-12}$ per entry. A normalized state and finite inputs are required. A zero or subnormal final normalization weight is rejected before the state is changed. This weight can differ from the absolute probability because common factors cancel. Probabilities that underflow to zero cannot be sampled, and draws very close to a CDF boundary can be sensitive to rounding.
- Sites and outcome labels are zero-based, even in Julia. Julia array element 1 holds bit 0's parameter. Operators in the C ABI use row-major interleaved doubles. Native callers must provide properly sized, disjoint writable buffers. No C++ exception crosses that ABI.
- The dedicated damping calls test the jump first. To match their trajectory labels with `KrausLayer`, list the jump operator before the no-jump operator. The specialized single-reference overload omits its draw. The per-site overload keeps a placeholder.
- A channel's chosen unraveling defines the recorded labels. A quantum error correction decoder should receive only physically observable records.
- The model accepts independent single-qubit channels applied to an entangled state. Correlated multi-qubit Kraus operators, memory kernels, time integration and construction of the channel from a master equation remain outside this interface.

[Prior art and positioning](prior-art.md) · [Benchmark methods](../benchmarks/README.md)

---

## 4. How does a tensor network change the calculation?

*Optional extension for matrix product states.*

In a mixed-canonical matrix product state (MPS), let $A_{\ell x r}$ be the center tensor. Here $x$ labels $b$ physical qubits, and the two link indices label orthonormal states of the left and right environments. For any chosen product of local Kraus operators $K$ on the center,

$$
\lVert K\psi\rVert^2 = \sum_{\ell,y,r}\left|\sum_x K_{yx} A_{\ell x r}\right|^2
            = \lVert K A\rVert_F^2.
$$

The equality follows by contracting the environment inner products to Kronecker deltas. For one qubit with damping probability $p$, the jump probability is therefore $p\sum_{\ell,r}|A_{\ell,1,r}|^2$. A tensor away from the center generally has a different environment metric. Applying this rule to arbitrary tensors can silently change the distribution.

The [Julia example](../examples/itensor.jl) places the physical indices first in column-major order. The flattened link labels are spectator bits with zero loss or identity channels. When the product of the link dimensions is not a power of two, we pad the spectator space to the next power of two with zeros. Local operators preserve this subspace. We unpack the normalized result and [move the center with ITensor](https://docs.itensor.org/ITensorMPS/stable/MPSandMPO.html) before scoring the next outcome. This carries the conditioning through the chain without a bond cutoff.

For link dimensions $\chi_L,\chi_R$, one center uses $D=2^b\chi_L\chi_R$ amplitudes before padding and fewer than $2D$ afterwards. KrausFlow accepts at most $2^{18}$ padded amplitudes per call. The number of qubits in the chain may be much larger. For comparable link dimensions $\chi$, damping costs $O(2^b\chi^2)$ per center and moving the center by dense factorization typically costs $O(2^b\chi^3)$. Grouping reduces the number of moves but grows the local space exponentially. The [profile](../benchmarks/README.md#itensor-mps-sweeps) measures both the local call and the full sweep.
