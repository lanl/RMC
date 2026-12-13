"""Regression tests for the optional PIS log-weight return interface."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmc.test.test_log_z_api import make_pis
from rmc.test.test_pis_importance_weights import reference_log_weights


@pytest.mark.parametrize("nsamples", [1, 8])
@pytest.mark.parametrize(
    "control",
    ["zero", "constant", "state_dependent"],
)
def test_log_weight_return_matches_default(nsamples, control):
    linear_sampler, _ = make_pis(0.4, control)
    log_sampler, _ = make_pis(0.4, control)

    key = jax.random.PRNGKey(2026)

    linear_paths, weights = linear_sampler.sample(
        nsamples, key
    )

    log_paths, log_weights = log_sampler.sample(
        nsamples, key, return_log_weights=True
    )

    assert len(linear_paths) == len(log_paths) == 5
    assert weights.shape == (nsamples,)
    assert log_weights.shape == (nsamples,)

    for linear_path, log_path in zip(linear_paths, log_paths):
        np.testing.assert_array_equal(linear_path, log_path)

    expected = reference_log_weights(
        log_sampler, log_paths
    )

    np.testing.assert_allclose(
        log_weights,
        expected,
        rtol=1e-5,
        atol=1e-5,
    )

    np.testing.assert_allclose(
        weights,
        jnp.exp(log_weights),
        rtol=1e-5,
        atol=1e-6,
    )

    expected_log_z = (
        jax.scipy.special.logsumexp(expected)
        - jnp.log(nsamples)
    )

    np.testing.assert_allclose(
        log_sampler.log_z_estimate,
        expected_log_z,
        atol=1e-5,
    )

    np.testing.assert_allclose(
        linear_sampler.log_z_estimate,
        log_sampler.log_z_estimate,
        atol=1e-6,
    )

    assert (
        linear_sampler.evaluation_counts
        == log_sampler.evaluation_counts
    )

    assert log_sampler.evaluation_counts["sampling"] == {
        "density": nsamples,
        "gradient": 0,
        "hvp": 0,
    }


@pytest.mark.parametrize("constant", [-1000.0, 1000.0])
def test_extreme_log_weights_remain_finite(constant):
    sampler, _ = make_pis(constant)

    paths, log_weights = sampler.sample(
        8,
        jax.random.PRNGKey(2026),
        return_log_weights=True,
    )

    assert len(paths) == 5
    assert log_weights.shape == (8,)
    assert np.all(np.isfinite(np.asarray(log_weights)))

    np.testing.assert_allclose(
        log_weights,
        constant,
        rtol=0,
        atol=1e-4,
    )

    np.testing.assert_allclose(
        sampler.log_z_estimate,
        constant,
        rtol=0,
        atol=1e-4,
    )

    assert sampler.evaluation_counts["sampling"] == {
        "density": 8,
        "gradient": 0,
        "hvp": 0,
    }
