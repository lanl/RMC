"""Regression tests for nested HMC initialization in SMC."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmc.modules.sampler import HMC, SMC
from rmc.test.test_smc_mutation_temperature import make_config


def initialization_config(randomized):
    config = make_config(
        stages=3,
        mutations=2,
        leapfrog_steps=3,
    )

    if randomized:
        del config["step_size"]

    return config


def positions():
    return jnp.array([
        [-1.0, 0.5],
        [0.2, -0.7],
        [1.5, 0.1],
        [-0.3, 1.2],
    ])


@pytest.mark.parametrize("seed", [2026, 2027, 2028])
def test_standalone_randomized_initialization(seed):
    hmc = HMC(initialization_config(True))

    key = jax.random.PRNGKey(seed)

    hmc.post_initialization(key, positions())

    assert not hmc.fix_step_size
    assert hmc.step_size_.shape == (4, 2)
    assert jnp.all(hmc.step_size_ >= 1e-4)
    assert jnp.all(hmc.step_size_ <= 5.1e-3)


@pytest.mark.parametrize("seed", [2026, 2027, 2028])
def test_smc_randomized_initialization(seed):
    smc = SMC(4, 3, initialization_config(True))

    key = jax.random.PRNGKey(seed)

    smc.post_initialization(key, positions())

    assert not smc.hmc_.fix_step_size
    assert smc.hmc_.step_size_.shape == (4, 2)
    assert jnp.all(smc.hmc_.step_size_ >= 1e-4)
    assert jnp.all(smc.hmc_.step_size_ <= 5.1e-3)


@pytest.mark.parametrize("randomized", [False, True])
@pytest.mark.parametrize("seed", [2026, 2027, 2028])
def test_nested_step_size_agreement(randomized, seed):
    config = initialization_config(randomized)

    hmc = HMC(config)
    smc = SMC(4, 3, config)

    key = jax.random.PRNGKey(seed)

    hmc.post_initialization(key, positions())
    smc.post_initialization(key, positions())

    np.testing.assert_array_equal(
        smc.hmc_.step_size_,
        hmc.step_size_,
    )


@pytest.mark.parametrize("randomized", [False, True])
@pytest.mark.parametrize("seed", [2026, 2027, 2028])
def test_initialization_key_agreement(randomized, seed):
    config = initialization_config(randomized)

    hmc = HMC(config)
    smc = SMC(4, 3, config)

    key = jax.random.PRNGKey(seed)

    key_hmc = hmc.post_initialization(key, positions())
    key_smc = smc.post_initialization(key, positions())

    np.testing.assert_array_equal(key_smc, key_hmc)

    if randomized:
        expected_key, _ = jax.random.split(key)
    else:
        expected_key = key

    np.testing.assert_array_equal(key_smc, expected_key)


@pytest.mark.parametrize("seed", [2026, 2027, 2028])
def test_first_randomized_mutation_moves_particles(
    seed, monkeypatch
):
    config = initialization_config(True)

    smc = SMC(4, 3, config)

    # Isolate one actual HMC mutation.
    smc.numsteps = 1

    initial = positions()

    key = smc.post_initialization(
        jax.random.PRNGKey(seed), initial
    )

    # Isolate integration from stochastic rejection.
    monkeypatch.setattr(
        "rmc.modules.sampler.accept_Metropolis",
        lambda key, old, new: jnp.ones(
            (old.shape[0], 1)
        ),
    )

    _, samples = smc.step(key, initial)

    displacement = jnp.linalg.norm(
        samples - initial, axis=-1
    )

    assert jnp.all(displacement > 1e-7)

    assert float(smc.hmc_.mean_acc) == 1.0


@pytest.mark.parametrize("randomized", [False, True])
def test_initialization_preserves_state_invariants(randomized):
    smc = SMC(
        4, 3, initialization_config(randomized)
    )

    smc.hmc_.first_derivative = False

    initial = positions()

    smc.post_initialization(
        jax.random.PRNGKey(2026), initial
    )

    np.testing.assert_array_equal(
        smc.hmc_.q_, initial
    )

    assert smc.hmc_.first_derivative

    assert smc.evaluation_counts == {
        "density": 0,
        "gradient": 0,
    }

    np.testing.assert_allclose(
        smc.logw,
        -jnp.log(4.0),
        atol=1e-7,
    )

    assert smc.logZ == 0.0


@pytest.mark.parametrize("randomized", [False, True])
def test_sampling_evaluation_counts(randomized):
    smc = SMC(
        4, 3, initialization_config(randomized)
    )

    smc.sample()

    particles = 4
    stages = 3
    mutations = 2
    leapfrog_steps = 3

    assert smc.evaluation_counts == {
        "density": (
            2 * particles * stages * (1 + mutations)
        ),
        "gradient": (
            particles * stages
            + particles * stages * mutations
            * (leapfrog_steps + 1)
        ),
    }
