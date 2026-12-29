"""Amplitude damping on an open quimb MPS with a dense local physical index.

The first physical bit in each group is the least significant one. The public
entry point canonicalizes an arbitrary input unless center_at_zero is promised.
"""

from time import perf_counter_ns

import numpy as np
from krausflow import damp_sites


def damp_mps(psi, losses, draws, *, width=1, center_at_zero=False):
    """Update psi in place and return a Boolean flag per physical qubit."""
    if not center_at_zero:
        psi.right_canonicalize_(normalize=True)
    return sweep(psi, losses, draws, width, damp_sites)[0]


def sweep(psi, losses, draws, width, kernel):
    """Profile one left-to-right sweep from a normalized center at site zero."""
    if psi.cyclic or not 1 <= width <= 18:
        raise ValueError("expected an open MPS with 1 to 18 physical bits per tensor")
    n = psi.L * width
    params = []
    for values in (losses, draws):
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (n,):
            raise ValueError("expected one loss and one draw per physical qubit")
        table = np.zeros((psi.L, 18))
        table[:, :width] = values.reshape(psi.L, width)
        params.append(table)
    flags = np.empty(n, dtype=bool)
    move_ns = kernel_ns = 0
    for j in range(psi.L):
        tensor = psi[j]
        axis = tensor.inds.index(psi.site_ind(j))
        last = axis == tensor.data.ndim - 1
        a = tensor.data if last else np.moveaxis(tensor.data, axis, -1)
        if a.shape[-1] != 1 << width or a.size > 1 << 18:
            raise ValueError("unexpected physical dimension or center exceeds 2^18 entries")
        bits = (a.size - 1).bit_length()
        # Flatten the links into spectator bits. Pad only the last spectator
        # sector, so no real amplitude can move to or from the unused tail.
        if a.size == 1 << bits:
            if a.dtype != np.complex128 or not (
                a.flags.c_contiguous and a.flags.writeable and a.flags.aligned
            ):
                a = np.require(a, dtype=np.complex128, requirements=["C", "W", "A"])
            v = a.reshape(-1)
        else:
            v = np.zeros(1 << bits, dtype=np.complex128)
            v[: a.size] = a.ravel()
        p, u = params[0][j, :bits], params[1][j, :bits]
        t = perf_counter_ns()
        mask = kernel(v, p, u)
        kernel_ns += perf_counter_ns() - t
        for k in range(width):
            flags[j * width + k] = bool(mask & (1 << k))
        out = v[: a.size].reshape(a.shape)
        tensor.modify(data=out if last else np.moveaxis(out, -1, axis))
        if j + 1 < psi.L:
            t = perf_counter_ns()
            psi.left_canonize_site(j)
            move_ns += perf_counter_ns() - t
    return flags, kernel_ns, move_ns


if __name__ == "__main__":
    import quimb.tensor as qtn

    state = qtn.MPS_rand_state(48, 16, dtype="complex128", seed=73)
    jumps = damp_mps(state, np.full(48, 0.1), np.random.default_rng(74).random(48))
    np.testing.assert_allclose(state.H @ state, 1, atol=1e-12, rtol=0)
    print("Jumped sites (zero-based)", np.flatnonzero(jumps))
