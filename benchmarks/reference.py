"""Readable implementations of the same trajectory algorithms used by KrausFlow.

The loop versions use Python numbers. The vector versions use NumPy slices.
The input and final state are complex128 NumPy arrays for all callers.
"""

from math import sqrt

import numpy as np


def damp_python(state, losses, draws):
    """Same shrinking array, doubling table, and forward scatter as damping.cpp."""
    size = len(state)
    x = memoryview(state).cast("B").cast("d")
    mass = [x[i] ** 2 + x[i + 1] ** 2 for i in range(0, 2 * size, 2)]
    if abs(sum(mass) - 1) > 1e-9:
        raise ValueError("norm")
    mask, n = 0, size
    for q, p in enumerate(losses):
        g = sum(mass[:n:2])
        e = sum(mass[1:n:2])
        if draws[q] < p * e / (g + e):
            mask |= 1 << q
            for i in range(n // 2):
                mass[i] = mass[2 * i + 1]
        else:
            for i in range(n // 2):
                mass[i] = mass[2 * i] + (1 - p) * mass[2 * i + 1]
        n //= 2
    mass[0] = 1 / sqrt(mass[0])
    for q, p in enumerate(losses):
        stride = 1 << q
        factor = 1.0 if mask & stride else sqrt(1 - p)
        for i in range(stride):
            mass[i + stride] = mass[i] * factor
    for i in range(size):
        if (i & mask) == mask:
            j = 2 * (i ^ mask)
            x[j], x[j + 1] = x[2 * i] * mass[i], x[2 * i + 1] * mass[i]
        if mask:
            x[2 * i] = x[2 * i + 1] = 0.0
    return mask


def magnitude_squared(z):
    """Original vectorized baseline."""
    return np.abs(z) ** 2


def component_squares(z):
    """Compute the same populations without taking complex magnitudes."""
    return z.real**2 + z.imag**2


def damp_numpy(state, losses, draws, populations=component_squares):
    mass = populations(state)
    if abs(mass.sum() - 1) > 1e-9:
        raise ValueError("norm")
    mask, n = 0, len(state)
    for q, p in enumerate(losses):
        g, e = mass[:n:2], mass[1:n:2]
        total_e = e.sum()
        if draws[q] < p * total_e / (g.sum() + total_e):
            mask |= 1 << q
            mass[: n // 2] = e.copy()
        else:
            mass[: n // 2] = g + (1 - p) * e
        n //= 2
    mass[0] = 1 / sqrt(mass[0])
    for q, p in enumerate(losses):
        s = 1 << q
        np.multiply(mass[:s], 1.0 if mask & s else sqrt(1 - p), out=mass[s : 2 * s])
    if mask:
        idx = np.arange(len(state))
        src = idx[(idx & mask) == mask]
        out = state[src] * mass[src]
        state.fill(0)
        state[src ^ mask] = out
    else:
        state *= mass
    return mask


def choose(ops, draw, total, weight):
    target = draw * total
    last = 0
    for j, op in enumerate(ops):
        p = weight(op)
        if p > 0:
            last = j
            if target < p:
                break
            target -= p
    return last


def fused(state, channels, draws, populations=None):
    """Conditional populations, two product tables and XOR permutation."""
    vectorized = populations is not None
    if vectorized:
        mass = populations(state)
        reduce_sum = np.sum
    else:
        mass = [abs(z) ** 2 for z in state.tolist()]
        reduce_sum = sum
    if abs(reduce_sum(mass) - 1) > 1e-9:
        raise ValueError("norm")
    labels, flip, split = [], 0, len(channels) // 2
    tables = [[1.0 + 0j], [1.0 + 0j]]
    n = len(state)
    for q, ops in enumerate(channels):
        g, e = reduce_sum(mass[:n:2]), reduce_sum(mass[1:n:2])

        def weight(k, g=g, e=e):
            a, b, c, d = k
            return g * (abs(a) ** 2 + abs(c) ** 2) + e * (abs(b) ** 2 + abs(d) ** 2)

        j = choose(ops, draws[q], g + e, weight)
        labels.append(j)
        a, b, c, d = ops[j]
        if b != 0 or c != 0:
            flip |= 1 << q
            a, d = c, b
        scale = max(abs(a), abs(d))
        a, d = a / scale, d / scale
        ix = int(q >= split)
        t = tables[ix]
        tables[ix] = [v * a for v in t] + [v * d for v in t]
        u, v = abs(a) ** 2, abs(d) ** 2
        if vectorized:
            mass[: n // 2] = u * mass[:n:2] + v * mass[1:n:2]
        else:
            for i in range(n // 2):
                mass[i] = u * mass[2 * i] + v * mass[2 * i + 1]
        n //= 2
    lo, hi = tables
    scale = 1 / sqrt(mass[0])
    if vectorized:
        out = state.reshape(len(hi), len(lo))
        out *= np.asarray(lo) * scale
        out *= np.asarray(hi)[:, None]
        if flip:
            state[:] = state[np.arange(len(state)) ^ flip]
    else:
        x = state.tolist()
        for i, z in enumerate(x):
            state[i ^ flip] = z * lo[i & (len(lo) - 1)] * hi[i >> split] * scale
    return tuple(labels)


def sequential(state, channels, draws, populations=None):
    """Full local matrix action, including phase-sensitive cross terms."""
    vectorized = populations is not None
    x = state.copy() if vectorized else state.tolist()

    def norm(z):
        return np.sum(populations(z)) if vectorized else sum(abs(a) ** 2 for a in z)

    if abs(norm(x) - 1) > 1e-9:
        raise ValueError("norm")
    labels = []
    for q, ops in enumerate(channels):
        s = 1 << q

        def action(op, x=x, s=s):
            a, b, c, d = op
            if vectorized:
                y = x.reshape(-1, 2, s)
                out = np.empty_like(y)
                out[:, 0] = a * y[:, 0] + b * y[:, 1]
                out[:, 1] = c * y[:, 0] + d * y[:, 1]
                return out.ravel()
            out = [0j] * len(x)
            for start in range(0, len(x), 2 * s):
                for i in range(start, start + s):
                    out[i] = a * x[i] + b * x[i + s]
                    out[i + s] = c * x[i] + d * x[i + s]
            return out

        j = choose(ops, draws[q], 1.0, lambda op: norm(action(op)))
        labels.append(j)
        y = action(ops[j])
        scale = 1 / sqrt(norm(y))
        x = y * scale if vectorized else [a * scale for a in y]
    state[:] = x
    return tuple(labels)
