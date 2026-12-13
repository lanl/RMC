"""Regression tests for SMC without HMC mutations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmc.modules.sampler import SMC
from rmc.test.test_smc_mutation_temperature import make_config


PARTICLES = 4
DIMENSION = 2
LEAPFROG_STEPS = 3


def positions():
    return jnp.array([
        [-1.0, 0.5],
        [0.2, -0.7],
        [1.5, 0.1],
        [-0.3, 1.2],
    ])


def ancestors():
    return jnp.array([0, 0, 2, 0])


def configure(stages, mutations, resampling):
    config = make_config(
        stages=stages,
        mutations=mutations,
        leapfrog_steps=LEAPFROG_STEPS,
    )

    config["ESS_thres"] = 1.0 if resampling else 0.0

    config["initial_sampler_cl"] = (
        lambda key, shape: positions()
    )

    return config


def prescribe_ancestors(monkeypatch):
    calls = []

    def deterministic_choice(key, a, shape, replace, p):
        calls.append(np.asarray(p))

        assert shape == (PARTICLES,)
        assert replace

        return ancestors()

    monkeypatch.setattr(
        "rmc.modules.sampler.jax.random.choice",
        deterministic_choice,
    )

    return calls


@pytest.mark.parametrize("mutations", [0, 1, 3])
@pytest.mark.parametrize("resampling", [False, True])
def test_stage_return_matches_internal_state(
    mutations, resampling, monkeypatch
):
    config = configure(1, mutations, resampling)

    smc = SMC(PARTICLES, 1, config)

    initial = positions()

    calls = prescribe_ancestors(monkeypatch)

    key = smc.post_initialization(
        jax.random.PRNGKey(2026), initial
    )

    _, returned = smc.step(key, initial)

    assert len(calls) == int(resampling)

    np.testing.assert_array_equal(
        returned, smc.hmc_.q_
    )

    if mutations == 0:
        expected = (
            initial[ancestors()]
            if resampling
            else initial
        )

        np.testing.assert_array_equal(
            returned, expected
        )


@pytest.mark.parametrize("resampling", [False, True])
def test_zero_mutation_weights_and_log_normalizer(
    resampling, monkeypatch
):
    smc = SMC(
        PARTICLES,
        1,
        configure(1, 0, resampling),
    )

    initial = positions()

    calls = prescribe_ancestors(monkeypatch)

    key = smc.post_initialization(
        jax.random.PRNGKey(2026), initial
    )

    expected_logw = (
        -jnp.log(float(PARTICLES))
        -1.5 * jnp.sum(initial**2, axis=-1)
    )

    expected_logz = jax.scipy.special.logsumexp(
        expected_logw
    )

    smc.step(key, initial)

    assert len(calls) == int(resampling)

    np.testing.assert_allclose(
        smc.log_z_estimate,
        expected_logz,
        rtol=1e-5,
        atol=1e-6,
    )

    if resampling:
        np.testing.assert_allclose(
            calls[0],
            jax.nn.softmax(expected_logw),
            rtol=1e-5,
            atol=1e-6,
        )

        np.testing.assert_allclose(
            smc.logw,
            -jnp.log(float(PARTICLES)),
            atol=1e-6,
        )

        np.testing.assert_allclose(
            smc.logZ,
            expected_logz,
            rtol=1e-5,
            atol=1e-6,
        )

        np.testing.assert_array_equal(
            smc.hmc_.q_,
            initial[ancestors()],
        )
    else:
        np.testing.assert_allclose(
            smc.logw,
            expected_logw,
            rtol=1e-5,
            atol=1e-6,
        )

        assert smc.logZ == 0.0


@pytest.mark.parametrize("stages", [1, 3])
@pytest.mark.parametrize("resampling", [False, True])
def test_zero_mutation_full_sampling(
    stages, resampling, monkeypatch
):
    smc = SMC(
        PARTICLES,
        stages,
        configure(stages, 0, resampling),
    )

    calls = prescribe_ancestors(monkeypatch)

    returned = smc.sample()

    assert len(calls) == (
        stages if resampling else 0
    )

    expected = (
        positions()[ancestors()]
        if resampling
        else positions()
    )

    np.testing.assert_array_equal(
        smc.hmc_.q_, expected
    )

    np.testing.assert_array_equal(
        returned, expected
    )


@pytest.mark.parametrize("stages", [1, 3])
@pytest.mark.parametrize("mutations", [0, 1, 3])
@pytest.mark.parametrize("resampling", [False, True])
def test_evaluation_accounting(
    stages, mutations, resampling, monkeypatch
):
    smc = SMC(
        PARTICLES,
        stages,
        configure(stages, mutations, resampling),
    )

    prescribe_ancestors(monkeypatch)

    smc.sample()

    expected_density = (
        2 * PARTICLES * stages * (1 + mutations)
    )

    if mutations == 0:
        expected_gradient = 0
    else:
        expected_gradient = (
            PARTICLES * stages
            + PARTICLES * stages * mutations
            * (LEAPFROG_STEPS + 1)
        )

    assert smc.evaluation_counts == {
        "density": expected_density,
        "gradient": expected_gradient,
    }

    assert len(smc.hmc_.qall) == stages * mutations
