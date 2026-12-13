"""Regression tests for single-use classical sampler instances."""

import numpy as np
import jax.numpy as jnp
import pytest

from rmc.modules.sampler import HMC, RWMH, SMC
from rmc.modules.svgd import SVGD
from rmc.test.test_smc_mutation_temperature import make_config


SAMPLERS = [
    "hmc",
    "tempered_hmc",
    "rwmh",
    "smc_zero",
    "smc_mutation",
    "svgd",
]


class StationaryGaussian:
    def log_target_proposal(self, q, tempering=None):
        return -0.5 * jnp.sum(q**2, axis=-1)

    def der_log_target_proposal(self, q, tempering=None):
        return -q


def make_sampler(name):
    config = make_config(
        stages=3,
        mutations=2,
        leapfrog_steps=3,
    )

    if name == "tempered_hmc":
        return HMC(config)

    if name == "smc_zero":
        config["numsteps"] = 0
        return SMC(4, 3, config)

    if name == "smc_mutation":
        return SMC(4, 3, config)

    del config["tempering_fn"]
    config["density_cl"] = StationaryGaussian()

    if name == "hmc":
        return HMC(config)

    if name == "rwmh":
        return RWMH(config)

    if name == "svgd":
        config["kernel_parameter"] = 1.0
        config["update_weight"] = 0.9
        return SVGD(4, config)

    raise ValueError(name)


@pytest.mark.parametrize("name", SAMPLERS)
def test_first_run_is_reproducible(name):
    first = make_sampler(name)
    second = make_sampler(name)

    x1 = first.sample()
    x2 = second.sample()

    assert x1.shape == (4, 2)
    assert np.all(np.isfinite(x1))

    np.testing.assert_array_equal(x1, x2)

    assert first.itnum == 2
    assert second.itnum == 2

    assert first.evaluation_counts == second.evaluation_counts

    assert sum(first.evaluation_counts.values()) > 0


@pytest.mark.parametrize("name", SAMPLERS)
def test_repeated_sampling_is_rejected(name, monkeypatch):
    sampler = make_sampler(name)

    sampler.sample()

    counts = dict(sampler.evaluation_counts)
    iteration = sampler.itnum

    original_draw = sampler.draw_initial_sample
    draw_calls = []

    def recorded_draw(key):
        draw_calls.append(True)
        return original_draw(key)

    monkeypatch.setattr(
        sampler,
        "draw_initial_sample",
        recorded_draw,
    )

    with pytest.raises(RuntimeError, match="single-use"):
        sampler.sample()

    assert draw_calls == []
    assert sampler.itnum == iteration
    assert sampler.evaluation_counts == counts


@pytest.mark.parametrize("name", SAMPLERS)
def test_failed_run_prevents_reuse(name, monkeypatch):
    sampler = make_sampler(name)

    def failed_draw(key):
        raise ValueError("Injected initialization failure")

    with monkeypatch.context() as patch:
        patch.setattr(
            sampler,
            "draw_initial_sample",
            failed_draw,
        )

        with pytest.raises(
            ValueError,
            match="Injected initialization failure",
        ):
            sampler.sample()

    counts = dict(sampler.evaluation_counts)

    with pytest.raises(RuntimeError, match="single-use"):
        sampler.sample()

    assert sampler.evaluation_counts == counts
