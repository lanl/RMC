"""Regression tests for the LFIS and PIS normalization API."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from rmc.modules.lfis import LiouvilleFlow
from rmc.modules.pis import PathIntegralSampler
from rmc.test.test_pis_importance_weights import (
    BrownianTerminalTarget,
    reference_log_weights,
)


class ShiftedStandardGaussian:
    def __init__(self, constant):
        self.constant = constant

    def log_target(self, x):
        return (
            -0.5 * jnp.sum(x**2, axis=-1)
            -0.5 * x.shape[-1] * jnp.log(2.0 * jnp.pi)
            + self.constant
        )

    def der_log_target_proposal(self, x, tempering=None):
        return -x


class ZeroFlow(nnx.Module):
    def __call__(self, x):
        return jnp.zeros_like(x)

    def nn_divergence(self, x):
        return jnp.zeros(x.shape[0])


class DeterministicControl(nnx.Module):
    def __init__(self, kind):
        self.kind = kind

    def eval(self):
        pass

    def __call__(self, x, t):
        if self.kind == "zero":
            return jnp.zeros_like(x)

        vector = 0.15 * jnp.arange(1, x.shape[-1] + 1)
        constant = jnp.broadcast_to(vector, x.shape)

        if self.kind == "constant":
            return constant

        if self.kind == "state_dependent":
            return constant - 0.25 * x + 0.1 * t

        raise ValueError(self.kind)


def make_lfis(monkeypatch, constant=0.0):
    monkeypatch.setattr(
        "rmc.modules.lfis.NN_LiouvilleFlow",
        lambda config: ZeroFlow(),
    )

    monkeypatch.setattr(
        "rmc.modules.lfis.load_model",
        lambda model, root, name: model,
    )

    target = ShiftedStandardGaussian(constant)

    config = {
        "dim": 2,
        "root_path": "unused",
    }

    sampler = LiouvilleFlow(
        config,
        target,
        lambda t: (t, 1.0),
    )

    sampler.tlst.extend([0.5, 1.0])

    return sampler, target


def make_pis(constant=0.0, control="zero"):
    config = {
        "seed": 0,
        "dim": 2,
        "layer_widths": [8, 8],
        "activation_func": nnx.silu,
        "nn_type": "time_concat",
    }

    target = BrownianTerminalTarget(0.5, constant)

    sampler = PathIntegralSampler(
        config,
        target,
        h=0.125,
        T=4,
    )

    sampler.nnmodel = DeterministicControl(control)

    return sampler, target


def key(seed=2026):
    return jax.random.PRNGKey(seed)


def test_lfis_initial_estimate(monkeypatch):
    sampler, _ = make_lfis(monkeypatch)
    assert sampler.log_z_estimate is None


def test_pis_initial_estimate():
    sampler, _ = make_pis()
    assert sampler.log_z_estimate is None


@pytest.mark.parametrize("constant", [-0.8, 0.0, 1.3])
@pytest.mark.parametrize("nsamples", [1, 8])
@pytest.mark.parametrize("withw", [False, True])
def test_lfis_public_estimate(
    constant, nsamples, withw, monkeypatch
):
    sampler, _ = make_lfis(monkeypatch, constant)

    paths, logw, logz = sampler.sample(
        nsamples, withw, key()
    )

    np.testing.assert_allclose(
        logz, constant, atol=1e-5
    )

    np.testing.assert_allclose(
        sampler.log_z_estimate, logz, atol=1e-5
    )

    np.testing.assert_allclose(
        logw, 0.0, atol=1e-5
    )

    np.testing.assert_array_equal(
        paths[0], paths[-1]
    )

    assert len(paths) == 3

    assert sampler.evaluation_counts["sampling"] == {
        "density": 2 * nsamples,
        "gradient": 2 * nsamples,
        "hvp": 0,
    }


@pytest.mark.parametrize("withw", [False, True])
def test_lfis_training_preserves_estimate(
    withw, monkeypatch
):
    sampler, target = make_lfis(monkeypatch, 0.4)

    sampler.sample(3, withw, key(), train=True)

    assert sampler.log_z_estimate is None

    sampler.sample(4, withw, key())

    previous = sampler.log_z_estimate

    target.constant = 1.2

    result = sampler.sample(
        2, withw, key(2027), train=True
    )

    assert len(result) == 2

    np.testing.assert_allclose(
        sampler.log_z_estimate, previous, atol=1e-6
    )

    assert sampler.evaluation_counts["training"] == {
        "density": 10,
        "gradient": 10,
        "hvp": 0,
    }

    assert sampler.evaluation_counts["sampling"] == {
        "density": 8,
        "gradient": 8,
        "hvp": 0,
    }


def test_lfis_replaces_previous_estimate(monkeypatch):
    sampler, target = make_lfis(monkeypatch, 0.4)

    sampler.sample(4, True, key())

    np.testing.assert_allclose(
        sampler.log_z_estimate, 0.4, atol=1e-5
    )

    target.constant = -0.7

    _, _, logz = sampler.sample(
        3, True, key(2027)
    )

    np.testing.assert_allclose(
        sampler.log_z_estimate, -0.7, atol=1e-5
    )

    np.testing.assert_allclose(
        sampler.log_z_estimate, logz, atol=1e-6
    )

    assert sampler.evaluation_counts["sampling"] == {
        "density": 14,
        "gradient": 14,
        "hvp": 0,
    }


@pytest.mark.parametrize("constant", [-0.8, 0.0, 1.3])
@pytest.mark.parametrize("nsamples", [1, 8])
def test_pis_public_estimate(constant, nsamples):
    sampler, _ = make_pis(constant)

    paths, weights = sampler.sample(nsamples, key())

    np.testing.assert_allclose(
        sampler.log_z_estimate, constant, atol=1e-5
    )

    np.testing.assert_allclose(
        sampler.log_z_estimate,
        jnp.log(jnp.mean(weights)),
        atol=1e-5,
    )

    assert weights.shape == (nsamples,)
    assert len(paths) == 5

    assert sampler.evaluation_counts["sampling"] == {
        "density": nsamples,
        "gradient": 0,
        "hvp": 0,
    }


@pytest.mark.parametrize("constant", [-1000.0, 1000.0])
def test_pis_extreme_log_weights(constant):
    sampler, _ = make_pis(constant)

    _, weights = sampler.sample(8, key())

    assert np.isfinite(
        np.asarray(sampler.log_z_estimate)
    )

    np.testing.assert_allclose(
        sampler.log_z_estimate, constant, atol=1e-4
    )

    if constant < 0:
        assert np.all(np.asarray(weights) == 0)
    else:
        assert np.all(np.isinf(np.asarray(weights)))

    assert sampler.evaluation_counts["sampling"]["density"] == 8


@pytest.mark.parametrize(
    "control", ["constant", "state_dependent"]
)
def test_pis_explicit_path_ratio(control):
    sampler, _ = make_pis(0.4, control)

    paths, weights = sampler.sample(8, key())

    expected_logw = reference_log_weights(
        sampler, paths
    )

    expected_logz = (
        jax.scipy.special.logsumexp(expected_logw)
        - jnp.log(8)
    )

    np.testing.assert_allclose(
        sampler.log_z_estimate,
        expected_logz,
        rtol=1e-5,
        atol=1e-5,
    )

    np.testing.assert_allclose(
        weights,
        jnp.exp(expected_logw),
        rtol=1e-5,
        atol=1e-6,
    )

    assert sampler.evaluation_counts["sampling"]["density"] == 8


def test_pis_replaces_previous_estimate():
    sampler, target = make_pis(0.4)

    sampler.sample(4, key())

    np.testing.assert_allclose(
        sampler.log_z_estimate, 0.4, atol=1e-5
    )

    target.log_z = -0.7

    sampler.sample(3, key(2027))

    np.testing.assert_allclose(
        sampler.log_z_estimate, -0.7, atol=1e-5
    )

    assert sampler.evaluation_counts["sampling"] == {
        "density": 7,
        "gradient": 0,
        "hvp": 0,
    }
