"""Independent dense products for heterogeneous channels and both execution paths."""

from itertools import product

import numpy as np
import pytest
from krausflow import KrausLayer, damp_sites

I = np.eye(2, dtype=complex)
X = I[::-1]
Z = np.diag([1, -1])
Y = np.array([[0, -1j], [1j, 0]])
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
RESET = [np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]])]
TRI = [np.sqrt(0.3) * X, np.sqrt(0.2) * Y, np.sqrt(0.5) * Z]
FOUR = [
    np.sqrt(0.6) * np.diag([1, 0.8]),
    np.sqrt(0.6) * np.array([[0, 0.6], [0, 0]]),
    np.sqrt(0.4) * np.diag([0.8, 1]),
    np.sqrt(0.4) * np.array([[0, 0], [0.6, 0]]),
]


def dense_branches(channels, x):
    answer = {}
    for labels in product(*(range(len(c)) for c in channels)):
        matrix = np.eye(1)
        for q in reversed(range(len(channels))):
            matrix = np.kron(matrix, channels[q][labels[q]])
        y = matrix @ x
        answer[labels] = (np.vdot(y, y).real, y)
    return answer


@pytest.mark.parametrize(
    "channels,path",
    [
        ([TRI, RESET, FOUR], "fused"),
        ([FOUR, [I], TRI, RESET], "fused"),
        ([[H], TRI, [k @ H for k in RESET]], "sequential"),
        ([[k @ np.diag([1, 1j]) @ H for k in FOUR], [H @ k for k in TRI]], "sequential"),
    ],
)
def test_conditional_tree(channels, path):
    rng = np.random.default_rng(285)
    size = 1 << len(channels)
    x = rng.normal(size=size) + 1j * rng.normal(size=size)
    x /= np.linalg.norm(x)
    layer = KrausLayer(channels)
    branches = dense_branches(channels, x)
    assert sum(p for p, _ in branches.values()) == pytest.approx(1.0)
    for labels, (p, y) in branches.items():
        if p < 1e-14:
            continue
        # Probe both edges of each conditional interval, independent of native CDFs.
        for edge in [1e-7, 0.5, 1 - 1e-7]:
            draws = []
            for q, j in enumerate(labels):
                weights = np.zeros(len(channels[q]))
                for key, (prob, _) in branches.items():
                    if key[:q] == labels[:q]:
                        weights[key[q]] += prob
                draws.append((weights[:j].sum() + edge * weights[j]) / weights.sum())
            actual = x.copy()
            assert layer.apply(actual, np.array(draws)) == (labels, path)
            np.testing.assert_allclose(actual, y / np.sqrt(p), atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize("n", [1, 2, 6, 11, 17, 18])
def test_general_matches_damping(n):
    rng = np.random.default_rng(7)
    p = rng.random(n)
    p[1::4] = 0
    x = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    x /= np.linalg.norm(x)
    channels = [[np.array([[0, np.sqrt(r)], [0, 0]]), np.diag([1, np.sqrt(1 - r)])] for r in p]
    y = x.copy()
    u = rng.random(n)
    mask = damp_sites(x, p, u)
    labels, path = KrausLayer(channels).apply(y, u)
    assert path == "fused"
    assert tuple(int(not (mask & (1 << q))) for q in range(n)) == labels
    np.testing.assert_allclose(y, x, rtol=1e-12, atol=1e-13)


def test_interference_zero_branch_and_roundoff():
    # The +/- states have equal basis populations but opposite X measurements.
    layer = KrausLayer([[k @ H for k in RESET]])
    for j in [0, 1]:
        x = H[:, j].astype(complex)
        assert layer.apply(x, np.array([0.0])) == ((j,), "sequential")
        np.testing.assert_allclose(x, [1, 0])
    x = np.array([1, 0], complex)
    z = 0 * I
    for u in [0.0, np.nextafter(1.0, 0.0)]:
        assert KrausLayer([[z, I, z]]).apply(x, np.array([u])) == ((1,), "fused")
    tiny = 1e-14
    _, path = KrausLayer([[[[1, tiny], [-tiny, 1]]]]).apply(x, np.array([0.0]))
    assert path == "sequential" and x[1] != 0


def test_invalid_inputs_are_atomic():
    x = np.array([0, 1j, 0, 0])
    for sets in [[], [[]], [[np.eye(3)]], [[1, 2, 3]]]:
        with pytest.raises(ValueError):
            KrausLayer(sets)
    for sets in [[[H], [I * 2]], [[I], [I * np.nan]], [[X], [[[1, 1], [0, 0]]]]]:
        with pytest.raises(ValueError):
            KrausLayer(sets).apply(x, np.zeros(2))
        np.testing.assert_array_equal(x, [0, 1j, 0, 0])
    for u in [np.zeros(1), np.ones(2), x.view(float)[:2], np.array([0, np.nan])]:
        with pytest.raises(ValueError):
            KrausLayer([[H], [I]]).apply(x, u)
        np.testing.assert_array_equal(x, [0, 1j, 0, 0])
    with pytest.raises(ArithmeticError):
        KrausLayer([[I], [X]]).apply(2 * x, np.zeros(2))


@pytest.mark.parametrize("path", ["damping", "fused", "sequential"])
def test_subnormal_branch_is_atomic(path):
    # The probability rounds to the smallest positive double. Its square
    # root is a poor estimate of the surviving amplitude (about 10% off).
    original = np.array([1.0, 2e-162j])
    state = original.copy()
    draws = np.zeros(1)
    with pytest.raises(ArithmeticError):
        if path == "damping":
            damp_sites(state, np.ones(1), draws)
        else:
            jump = [[0, 1], [0, 0]] if path == "fused" else [[0, 0.8], [0, 0.6]]
            KrausLayer([[jump, [[1, 0], [0, 0]]]]).apply(state, draws)
    np.testing.assert_array_equal(state, original)


def test_rare_normal_branch_keeps_phase():
    original = np.array([1.0, 1e-150j])
    state = original.copy()
    assert damp_sites(state, np.ones(1), np.zeros(1)) == 1
    np.testing.assert_allclose(state, [1j, 0], atol=1e-14, rtol=0)
    state = original.copy()
    assert KrausLayer([[RESET[1], RESET[0]]]).apply(state, np.zeros(1)) == ((0,), "fused")
    np.testing.assert_allclose(state, [1j, 0], atol=1e-14, rtol=0)
