"""Local Kraus trajectories for dense pure states."""

from operator import index

import numpy as np

from . import _native

__version__ = "0.2.0a2"
__all__ = ["KrausLayer", "damp", "damp_sites"]


def damp(state, loss: float, draws, *, reference: int | None = None) -> int:
    """Mutate a normalized complex128 vector and return its jump bit mask.

    Qubit 0 is the least significant bit. Supply one float64 uniform in [0, 1)
    per damped site in ascending order. Set reference to a zero-based bit to
    exclude that site and its draw. Buffers must be disjoint and contiguous.
    """
    if reference is None:
        bit = -1
    else:
        bit = index(reference)
        if isinstance(reference, bool) or bit < 0:
            raise ValueError("reference must be a nonnegative bit index or None")
    return _native.damp(state, loss, draws, bit)


def damp_sites(state, losses, draws) -> int:
    """Sample independent local losses in place and return the jump bit mask.

    Supply a writable, normalized complex128 vector and two contiguous float64
    vectors in ascending bit order. Each qubit gets a loss in [0, 1] and a
    uniform in [0, 1), even when its loss is zero. Bit 0 is least significant.
    The state buffer must not overlap either input.
    """
    return _native.damp_sites(state, losses, draws)


class KrausLayer:
    """Pack one nonempty sequence of 2x2 Kraus matrices per qubit, low bit first.

    Every local set must satisfy sum(K.conj().T @ K) = I. The native call
    checks completeness, shapes, uniforms and normalization before writing.
    """

    def __init__(self, channels):
        sets = [np.asarray(c, dtype=np.complex128) for c in channels]
        if not 1 <= len(sets) <= 18:
            raise ValueError("expected 1 to 18 channels")
        if any(c.ndim != 3 or c.shape[1:] != (2, 2) or len(c) == 0 for c in sets):
            raise ValueError("each channel needs shape (outcomes, 2, 2)")
        self._counts = tuple(map(len, sets))
        self._ops = np.concatenate(sets).ravel(order="C")
        self._ops.flags.writeable = False

    def apply(self, state, draws):
        """Mutate state. Return (zero-based local outcomes, 'fused' or 'sequential')."""
        return _native.apply(state, self._ops, self._counts, draws)
