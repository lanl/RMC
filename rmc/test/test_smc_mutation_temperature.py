"""Regression tests for SMC mutation temperatures."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmc.modules.sampler import SMC


class TemperedGaussian:
    def log_target_proposal(self, q, tempering):
        return (
            -0.5 * (1.0 + 3.0 * tempering)
            * jnp.sum(q**2, axis=-1)
        )

    def der_log_target_proposal(self, q, tempering):
        return -(1.0 + 3.0 * tempering) * q


def make_config(stages=3, mutations=2, leapfrog_steps=3):
    return {
        "seed": 2026,
        "sample_shape": (4, 2),
        "initial_sampler_cl": lambda key, shape: (
            jax.random.normal(key, shape=shape + (2,))
        ),
        "maxiter": stages,
        "numsteps": mutations,
        "numleapfrog": leapfrog_steps,
        "step_size": 0.05,
        "log_freq": stages + 1,
        "density_cl": TemperedGaussian(),
        "ESS_thres": 0.0,
        "tempering_fn": lambda k: k / stages,
    }


@pytest.mark.parametrize("stages", [1, 3, 5])
@pytest.mark.parametrize("mutations", [1, 3])
def test_mutation_temperature(stages, mutations, monkeypatch):
    sampler = SMC(
        4, stages, make_config(stages, mutations)
    )

    observed = []
    original_step = sampler.hmc_.step

    def recorded_step(key, samples):
        observed.append(float(sampler.hmc_.tempering))
        return original_step(key, samples)

    monkeypatch.setattr(
        sampler.hmc_, "step", recorded_step
    )

    sampler.sample()

    expected = np.repeat(
        np.arange(1, stages + 1) / stages,
        mutations,
    )

    np.testing.assert_allclose(
        observed, expected, rtol=0, atol=1e-7
    )

    assert observed[-1] == 1.0
