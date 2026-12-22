"""Tests for debiased Sinkhorn divergence."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rmc.metrics.sinkhorn as sinkhorn

from rmc.metrics.sinkhorn import (
    SinkhornNumericalError,
    sinkhorn_divergence,
)
from rmc.metrics.wasserstein import wasserstein


def test_point_masses():
    x = jnp.array([[0.0, 0.0]])
    y = jnp.array([[3.0, 4.0]])

    for epsilon in (0.1, 1.0, 10.0):
        result = sinkhorn_divergence(x, y, epsilon=epsilon)
        np.testing.assert_allclose(result, 25.0, rtol=1e-6)


@pytest.mark.parametrize("epsilon", [0.1, 0.5, 2.0])
def test_translation(epsilon):
    x = jnp.array([[0.0, 0.0], [2.0, 0.0]])
    y = x + jnp.array([0.0, 1.0])

    result = sinkhorn_divergence(x, y, epsilon=epsilon)

    np.testing.assert_allclose(result, 1.0, rtol=1e-4, atol=1e-5)


def test_identical_distributions():
    x = jnp.array([[0.0, 0.0], [2.0, 1.0], [4.0, -1.0]])

    result = sinkhorn_divergence(x, x)

    np.testing.assert_allclose(result, 0.0, atol=1e-5)


def test_symmetry():
    x = jnp.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]])
    y = jnp.array([[0.5, 1.0], [2.0, 2.0], [4.0, 0.0]])

    forward = sinkhorn_divergence(x, y, epsilon=2.0, objective_atol=1e-7, objective_rtol=0.0)
    backward = sinkhorn_divergence(y, x, epsilon=2.0, objective_atol=1e-7, objective_rtol=0.0)

    np.testing.assert_allclose(forward, backward, atol=1e-4)


def test_permutation_invariance():
    x = jnp.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]])
    y = jnp.array([[0.5, 1.0], [2.0, 2.0], [4.0, 0.0]])

    original = sinkhorn_divergence(x, y, epsilon=2.0, objective_atol=1e-7, objective_rtol=0.0)
    permuted = sinkhorn_divergence(
        x[jnp.array([2, 0, 1])],
        y[jnp.array([1, 2, 0])],
        epsilon=2.0,
        objective_atol=1e-7,
        objective_rtol=0.0,
    )

    np.testing.assert_allclose(original, permuted, atol=1e-4)


def test_small_regularization_matches_exact_ot():
    x = jnp.array([[0.0, 0.0], [2.0, 0.0]])
    y = jnp.array([[0.0, 1.0], [3.0, 1.0]])

    exact_squared = float(wasserstein(x, y) ** 2)
    result = float(sinkhorn_divergence(x, y, epsilon=0.05))

    np.testing.assert_allclose(result, exact_squared, atol=0.05)


def test_integer_samples():
    x = jnp.array([[0, 0], [2, 0]])
    y = jnp.array([[0, 1], [2, 1]])

    np.testing.assert_allclose(
        sinkhorn_divergence(x, y),
        1.0,
        rtol=1e-4,
    )


@pytest.mark.parametrize(
    "x,y",
    [
        (jnp.ones((3, 2)), jnp.ones((4, 2))),
        (jnp.ones((3, 2)), jnp.ones((3, 3))),
        (jnp.ones((3,)), jnp.ones((3,))),
        (jnp.ones((0, 2)), jnp.ones((0, 2))),
        (jnp.ones((3, 0)), jnp.ones((3, 0))),
    ],
)
def test_invalid_shapes(x, y):
    with pytest.raises(ValueError):
        sinkhorn_divergence(x, y)


def test_invalid_parameters():
    x = jnp.ones((3, 2))

    for epsilon in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            sinkhorn_divergence(x, x, epsilon=epsilon)

    with pytest.raises(ValueError):
        sinkhorn_divergence(x, x, objective_atol=0.0, objective_rtol=0.0)

    with pytest.raises(ValueError):
        sinkhorn_divergence(x, x, max_iterations=0)


def test_nonfinite_samples():
    x = jnp.array([[0.0, 0.0], [jnp.nan, 1.0]])
    y = jnp.ones((2, 2))

    with pytest.raises(ValueError):
        sinkhorn_divergence(x, y)


def test_nonconvergence():
    x = jnp.array([[0.0], [1.0], [3.0]])
    y = jnp.array([[0.0], [2.0], [5.0]])

    with pytest.raises(SinkhornNumericalError, match="did not converge"):
        sinkhorn_divergence(
            x,
            y,
            epsilon=0.5,
            objective_atol=1e-8,
            objective_rtol=0.0,
            max_iterations=1,
        )


def exact_two_point_ot(x, y, epsilon):
    """Analytical entropic OT for two uniform two-point measures."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    cost = np.sum(
        (x[:, None, :] - y[None, :, :]) ** 2,
        axis=-1,
    )

    delta = (
        cost[0, 0] + cost[1, 1]
        - cost[0, 1] - cost[1, 0]
    )

    z = delta / (2 * epsilon)

    t = 0.5 * np.exp(-np.logaddexp(0.0, z))
    s = 0.5 * np.exp(-np.logaddexp(0.0, -z))

    p = np.array([[t, s], [s, t]])

    positive = p > 0

    kl = np.sum(
        p[positive] * np.log(4 * p[positive])
    )

    return np.sum(p * cost) + epsilon * kl


def exact_two_point_divergence(x, y, epsilon):
    return (
        exact_two_point_ot(x, y, epsilon)
        - 0.5 * exact_two_point_ot(x, x, epsilon)
        - 0.5 * exact_two_point_ot(y, y, epsilon)
    )


def test_rounding_zero_marginals():
    p = np.array([
        [0.8, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.2],
    ])

    a = np.full(3, 1.0 / 3)
    b = a.copy()

    q = sinkhorn._round_transport_coupling(p, a, b)

    assert np.all(q >= 0)

    np.testing.assert_allclose(
        q.sum(axis=1), a, atol=1e-12
    )

    np.testing.assert_allclose(
        q.sum(axis=0), b, atol=1e-12
    )


def test_rounding_preserves_feasible_coupling():
    p = np.array([
        [0.25, 0.25],
        [0.25, 0.25],
    ])

    a = np.full(2, 0.5)

    q = sinkhorn._round_transport_coupling(p, a, a)

    np.testing.assert_array_equal(q, p)


def test_entropy_underflow():
    cost = np.array([
        [0.0, 1e4],
        [1e4, 0.0],
    ])

    u = np.full(2, -np.log(2.0))
    v = np.zeros(2)

    lower, upper, residual = sinkhorn._transport_bounds(
        cost, 0.1, u, v
    )

    exact = 0.1 * np.log(2.0)

    assert np.isfinite(lower)
    assert np.isfinite(upper)
    assert lower <= exact <= upper
    assert residual < 1e-12


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_internal_potentials(invalid):
    cost = np.ones((2, 2))
    u = np.array([0.0, invalid])
    v = np.zeros(2)

    with pytest.raises(RuntimeError, match="Nonfinite"):
        sinkhorn._transport_bounds(
            cost, 0.1, u, v
        )


def test_nonfinite_internal_cost():
    cost = np.array([
        [0.0, np.inf],
        [1.0, 0.0],
    ])

    with pytest.raises(RuntimeError, match="Nonfinite"):
        sinkhorn._transport_bounds(
            cost, 0.1, np.zeros(2), np.zeros(2)
        )


def test_precision_restoration_after_numerical_failure(
    monkeypatch,
):
    before = jax.config.jax_enable_x64

    def fail(*args, **kwargs):
        assert jax.config.jax_enable_x64
        raise RuntimeError("Injected numerical failure")

    monkeypatch.setattr(
        sinkhorn, "_transport_bounds", fail
    )

    with pytest.raises(
        RuntimeError, match="Injected numerical failure"
    ):
        sinkhorn_divergence([[0.0]], [[1.0]])

    assert jax.config.jax_enable_x64 == before


def test_accumulated_bounds_and_iteration_accounting():
    with sinkhorn._enable_x64():
        cost = jnp.asarray([
            [0.0, 4.0, 25.0],
            [1.0, 1.0, 16.0],
            [9.0, 1.0, 4.0],
        ], dtype=jnp.float64)

        state = sinkhorn._TransportState(
            cost,
            epsilon=0.1,
            max_iterations=500,
        )

        state.initialize(check_interval=10)

        while state.remaining > 0:
            old_lower = state.lower
            old_upper = state.upper
            old_gap = state.gap
            old_iterations = state.iterations

            count = min(50, state.remaining)

            state.refine(check_interval=50)

            assert state.lower >= old_lower
            assert state.upper <= old_upper
            assert state.gap <= old_gap

            assert state.iterations == (
                old_iterations + count
            )

        assert state.iterations == 500
        assert state.remaining == 0


def test_precision_isolation():
    before = jax.config.jax_enable_x64
    dtype_before = jnp.ones(2).dtype

    result = sinkhorn_divergence(
        [[0.0], [2.0]],
        [[1.0], [3.0]],
        epsilon=0.1,
    )

    assert np.isfinite(result)

    assert jax.config.jax_enable_x64 == before
    assert jnp.ones(2).dtype == dtype_before


def test_precision_isolation_after_exception():
    before = jax.config.jax_enable_x64

    with pytest.raises(ValueError):
        sinkhorn_divergence(
            [[0.0], [np.nan]],
            [[1.0], [3.0]],
        )

    assert jax.config.jax_enable_x64 == before




@pytest.mark.parametrize("epsilon", [0.05, 0.1, 0.5, 2.0])
def test_analytical_two_point_accuracy(epsilon):
    x = np.array([[0.0], [2.0]])
    y = np.array([[0.3], [3.0]])

    exact = exact_two_point_divergence(x, y, epsilon)

    atol = 1e-6
    rtol = 1e-5

    value = sinkhorn_divergence(
        x,
        y,
        epsilon=epsilon,
        objective_atol=atol,
        objective_rtol=rtol,
    )

    assert type(value) is float
    assert abs(value - exact) <= atol + rtol * abs(value) + 1e-9


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epsilon": True},
        {"epsilon": "invalid"},
        {"objective_atol": -1.0},
        {"objective_atol": np.nan},
        {"objective_atol": True},
        {"objective_rtol": -1.0},
        {"objective_rtol": np.inf},
        {"objective_rtol": "invalid"},
        {"max_iterations": 1.5},
        {"max_iterations": True},
        {"check_interval": 0},
        {"check_interval": 1.5},
        {"check_interval": True},
    ],
)
def test_objective_solver_invalid_parameters(kwargs):
    x = np.ones((3, 2))

    with pytest.raises(ValueError):
        sinkhorn_divergence(x, x, **kwargs)


@pytest.mark.parametrize("budget", [1, 2, 10, 25, 26, 51])
def test_small_continuation_budgets(budget):
    with sinkhorn._enable_x64():
        cost = jnp.asarray(
            [[0.0, 4.0, 25.0],
             [1.0, 1.0, 16.0],
             [9.0, 1.0, 4.0]],
            dtype=jnp.float64,
        )

        state = sinkhorn._TransportState(
            cost, epsilon=0.1, max_iterations=budget
        )

        state.initialize(check_interval=250)

        assert 1 <= state.iterations <= budget
        assert np.isfinite(state.lower)
        assert np.isfinite(state.upper)
        assert state.lower <= state.upper


@pytest.mark.parametrize("invalid", [np.inf, -np.inf])
def test_infinite_samples(invalid):
    with pytest.raises(ValueError):
        sinkhorn_divergence(
            [[0.0], [invalid]],
            [[0.0], [1.0]],
        )
