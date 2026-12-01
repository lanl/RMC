"""Regression tests for Gaussian random-walk Metropolis-Hastings."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmc.metrics.evaluation_counts import get_evaluation_counts
from rmc.modules.sampler import RWMH


class GaussianTarget:
    def log_target_proposal(self, q, tempering):
        return -0.5 * jnp.sum(q**2, axis=1)


class ConstantTarget:
    def log_target_proposal(self, q, tempering):
        return jnp.zeros(q.shape[0])


def make_config(
    chains=3,
    dimension=2,
    iterations=8,
    step_size=0.5,
    target=None,
):
    return {
        "seed": 42,
        "sample_shape": (chains, dimension),
        "initial_sampler_cl": lambda key, shape: jax.random.normal(key, shape=shape + (dimension,)),
        "maxiter": iterations,
        "step_size": step_size,
        "log_freq": iterations + 1,
        "density_cl": GaussianTarget() if target is None else target,
    }


def test_shapes_and_evaluation_counts():
    chains = 3
    iterations = 8

    sampler = RWMH(make_config(chains=chains, iterations=iterations))

    final_states = sampler.sample()
    trajectory = jnp.stack(sampler.qall, axis=1)

    assert final_states.shape == (chains, 2)
    assert trajectory.shape == (chains, iterations, 2)
    np.testing.assert_array_equal(final_states, trajectory[:, -1, :])

    expected = {
        "density": chains * (iterations + 1),
        "gradient": 0,
    }
    assert sampler.evaluation_counts == expected

    normalized = get_evaluation_counts(sampler)

    assert normalized["training"] == {
        "density": 0,
        "gradient": 0,
        "hvp": 0,
    }
    assert normalized["sampling"] == {
        "density": chains * (iterations + 1),
        "gradient": 0,
        "hvp": 0,
    }
    assert normalized["total"] == normalized["sampling"]


def test_reproducibility():
    config = make_config()

    first = RWMH(config)
    second = RWMH(config)

    np.testing.assert_array_equal(first.sample(), second.sample())
    np.testing.assert_array_equal(
        jnp.stack(first.qall),
        jnp.stack(second.qall),
    )


def test_constant_target_accepts_every_proposal():
    chains = 4
    iterations = 6

    sampler = RWMH(
        make_config(
            chains=chains,
            iterations=iterations,
            target=ConstantTarget(),
        )
    )

    sampler.sample()

    assert int(sampler.acceptances) == chains * iterations
    assert float(sampler.mean_acc) == 1.0


def test_rejection_preserves_cached_density():
    sampler = RWMH(make_config(step_size=1000.0))

    key = jax.random.PRNGKey(10)
    initial = jnp.zeros((3, 2))

    key = sampler.post_initialization(key, initial)
    original_logp = sampler.logp_.copy()

    _, states = sampler.step(key, initial)

    np.testing.assert_array_equal(states, initial)
    np.testing.assert_array_equal(sampler.logp_, original_logp)

    assert sampler.evaluation_counts["density"] == 6


@pytest.mark.parametrize(
    "step_size",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_invalid_step_size(step_size):
    with pytest.raises(ValueError):
        RWMH(make_config(step_size=step_size))


def test_tempering_is_rejected():
    config = make_config()
    config["tempering_fn"] = lambda t: t

    with pytest.raises(ValueError, match="stationary"):
        RWMH(config)
