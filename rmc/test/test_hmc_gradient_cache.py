"""Regression tests for the HMC gradient-cache lifecycle."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmc.modules.sampler import HMC, SMC
from rmc.test.test_smc_mutation_temperature import make_config


def positions():
    return jnp.array([
        [-1.0, 0.5],
        [0.2, -0.7],
        [1.5, 0.1],
        [-0.3, 1.2],
    ])


def momenta():
    return jnp.array([
        [0.3, -0.2],
        [-0.5, 0.4],
        [0.1, 0.8],
        [0.6, -0.1],
    ])


def reference_leapfrog(q, p, beta, h, steps):
    """Independent leapfrog implementation with fresh gradients."""
    precision = 1.0 + 3.0 * beta

    for _ in range(steps):
        p = p - 0.5 * h * precision * q
        q = q + h * p
        p = p - 0.5 * h * precision * q

    return q, p


def assert_correct_leapfrog(hmc, steps):
    q0 = hmc.q_.copy()
    p0 = hmc.p_rn_.copy()
    beta = hmc.tempering
    h = hmc.step_size_

    expected_q, expected_p = reference_leapfrog(
        q0, p0, beta, h, steps
    )

    hmc.compute_leapfrog_step(steps)

    np.testing.assert_allclose(
        hmc.q_, expected_q, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        hmc.p_rn_, expected_p, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        hmc.q_der_,
        (1.0 + 3.0 * beta) * hmc.q_,
        rtol=1e-5,
        atol=1e-6,
    )


def initialize_hmc(hmc):
    hmc.post_initialization(
        jax.random.PRNGKey(2026), positions()
    )
    hmc.tempering = 0.25
    hmc.p_rn_ = momenta()


def populate_cache(hmc):
    initialize_hmc(hmc)
    hmc.compute_leapfrog_step(1)


@pytest.mark.parametrize("steps", [1, 3])
def test_first_leapfrog(steps):
    hmc = HMC(make_config())
    initialize_hmc(hmc)

    assert_correct_leapfrog(hmc, steps)


@pytest.mark.parametrize("steps", [1, 3])
def test_valid_cache_reuse(steps):
    hmc = HMC(make_config())
    populate_cache(hmc)

    hmc.p_rn_ = momenta()

    before = hmc.evaluation_counts["gradient"]

    assert_correct_leapfrog(hmc, steps)

    after = hmc.evaluation_counts["gradient"]

    assert after - before == 4 * steps


@pytest.mark.parametrize("steps", [1, 3])
def test_temperature_change_invalidates_cache(steps):
    hmc = HMC(make_config())
    populate_cache(hmc)

    hmc.tempering = 0.75
    hmc.p_rn_ = momenta()

    assert_correct_leapfrog(hmc, steps)


@pytest.mark.parametrize("steps", [1, 3])
def test_hmc_reinitialization_invalidates_cache(steps):
    hmc = HMC(make_config())
    populate_cache(hmc)

    hmc.post_initialization(
        jax.random.PRNGKey(2027), positions() + 2.0
    )
    hmc.p_rn_ = momenta()

    assert_correct_leapfrog(hmc, steps)


@pytest.mark.parametrize("steps", [1, 3])
def test_smc_reinitialization_invalidates_cache(steps):
    smc = SMC(4, 3, make_config())
    populate_cache(smc.hmc_)

    smc.post_initialization(
        jax.random.PRNGKey(2027), positions() + 2.0
    )
    smc.hmc_.p_rn_ = momenta()

    assert_correct_leapfrog(smc.hmc_, steps)


@pytest.mark.parametrize("steps", [1, 3])
def test_smc_resampling_preserves_cache_validity(steps):
    smc = SMC(4, 3, make_config())
    populate_cache(smc.hmc_)

    # Force every resampled particle to be particle zero.
    smc.logw = jnp.array([
        0.0, -jnp.inf, -jnp.inf, -jnp.inf
    ])

    old_position = smc.hmc_.q_[0].copy()

    smc.resample(jax.random.PRNGKey(2028))

    np.testing.assert_array_equal(
        smc.hmc_.q_,
        jnp.broadcast_to(old_position, (4, 2)),
    )

    smc.hmc_.p_rn_ = momenta()

    assert_correct_leapfrog(smc.hmc_, steps)


@pytest.mark.parametrize(
    "schedule,refreshes",
    [
        ([0.0, 0.25, 0.5, 1.0], 3),
        ([0.0, 0.25, 0.25, 1.0], 2),
        ([0.0, 1.0, 1.0, 1.0], 1),
    ],
)
def test_smc_stage_cache_accounting(schedule, refreshes):
    particles = 4
    stages = 3
    mutations = 2
    leapfrog_steps = 3

    config = make_config(stages, mutations, leapfrog_steps)
    config["tempering_fn"] = lambda k: schedule[k]

    smc = SMC(particles, stages, config)
    smc.sample()

    assert smc.evaluation_counts == {
        "density": 2 * particles * stages * (1 + mutations),
        "gradient": (
            particles * refreshes
            + particles * stages * mutations
            * (leapfrog_steps + 1)
        ),
    }


@pytest.mark.parametrize("steps", [1, 3])
def test_resampled_cache_reuse_accounting(steps):
    smc = SMC(4, 3, make_config())
    populate_cache(smc.hmc_)

    smc.logw = jnp.array([
        0.0, -jnp.inf, -jnp.inf, -jnp.inf
    ])

    before = smc.evaluation_counts["gradient"]

    smc.resample(jax.random.PRNGKey(2028))

    assert smc.evaluation_counts["gradient"] == before

    smc.hmc_.p_rn_ = momenta()

    assert_correct_leapfrog(smc.hmc_, steps)

    assert smc.evaluation_counts["gradient"] - before == 4 * steps


@pytest.mark.parametrize("steps", [1, 3])
def test_reinitialization_refresh_accounting(steps):
    hmc = HMC(make_config())
    populate_cache(hmc)

    before = hmc.evaluation_counts["gradient"]

    hmc.post_initialization(
        jax.random.PRNGKey(2027), positions() + 2.0
    )
    hmc.p_rn_ = momenta()

    assert_correct_leapfrog(hmc, steps)

    assert hmc.evaluation_counts["gradient"] - before == (
        4 * (steps + 1)
    )
