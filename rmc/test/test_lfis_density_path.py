"""Regression tests for consistent LFIS initial density paths."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from rmc.modules.lfis import LiouvilleFlow
from rmc.utils.density import (
    BaseLogDensity,
    LogDensityPath,
    LogDensityPosterior,
)
from rmc.utils.packed_distributions import PackedMultivariateNormal
from rmc.utils.schedule import CosineSchedule, LinearSchedule


def gaussian_logpdf(x, mean, cov):
    residual = x - mean
    precision = jnp.linalg.inv(cov)
    return -0.5 * (
        jnp.sum((residual @ precision) * residual, axis=-1)
        + jnp.linalg.slogdet(cov)[1]
        + mean.size * jnp.log(2.0 * jnp.pi)
    )


def gaussian_score(x, mean, cov):
    return -(x - mean) @ jnp.linalg.inv(cov)


class GaussianTarget(BaseLogDensity):
    def __init__(self, mean, cov, log_z=0.4):
        self.mean = jnp.asarray(mean)
        self.cov = jnp.asarray(cov)
        self.log_z = log_z

    def log_target(self, x):
        return (
            gaussian_logpdf(x, self.mean, self.cov)
            + self.log_z
        )


class ExplicitPath(LogDensityPath):
    def __init__(self, initial, target):
        self.initial = initial
        self.target = target

    def log_initial(self, x):
        return self.initial.log_pdf(x).squeeze()

    def log_target(self, x):
        return self.target.log_target(x)


class ExplicitPosterior(LogDensityPosterior):
    def __init__(self, prior, likelihood):
        self.prior = prior
        self.likelihood = likelihood

    def log_prior(self, x):
        return self.prior.log_pdf(x).squeeze()

    def log_likelihood(self, x):
        return self.likelihood.log_target(x)


class ZeroFlow:
    def __call__(self, x):
        return jnp.zeros_like(x)

    def nn_divergence(self, x):
        return jnp.zeros(x.shape[0])


def make_config():
    return {
        "dim": 2,
        "seed": 0,
        "layer_widths": [8, 8],
        "activation_func": nnx.relu,
        "root_path": "unused",
    }


def make_reference(kind):
    if kind == "default":
        mean = jnp.zeros(2)
        cov = jnp.eye(2)
    else:
        mean = jnp.array([0.5, -0.7])
        cov = jnp.array([[1.5, 0.2], [0.2, 0.8]])

    dist = PackedMultivariateNormal(
        mean.reshape(1, 2),
        cov.reshape(1, 2, 2),
    )

    return mean, cov, dist


def make_target():
    return GaussianTarget(
        [-0.3, 1.2],
        [[0.6, -0.1], [-0.1, 1.8]],
    )


def evaluation_points():
    return jnp.array([
        [-1.0, 0.2],
        [0.0, 0.0],
        [1.1, -0.4],
    ])


@pytest.mark.parametrize("reference", ["default", "configured"])
@pytest.mark.parametrize("schedule_cls", [LinearSchedule, CosineSchedule])
@pytest.mark.parametrize("t", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_geometric_density_path(reference, schedule_cls, t):
    mean0, cov0, dist0 = make_reference(reference)
    target = make_target()
    config = make_config()

    if reference == "configured":
        config["dist0"] = dist0

    schedule = schedule_cls()
    sampler = LiouvilleFlow(config, target, schedule)

    x = evaluation_points()
    tau, dtau = schedule(t)

    log_initial = jax.vmap(
        lambda z: gaussian_logpdf(z, mean0, cov0)
    )(x)

    log_target = jax.vmap(target.log_target)(x)

    expected_log_density = (
        (1.0 - tau) * log_initial
        + tau * log_target
    )

    expected_score = (
        (1.0 - tau) * gaussian_score(x, mean0, cov0)
        + tau * gaussian_score(x, target.mean, target.cov)
    )

    expected_dt = dtau * (log_target - log_initial)

    actual_density = jax.vmap(
        lambda z: sampler.Dcl.log_target_proposal(z, tau)
    )(x)

    actual_score = sampler.evaluate_score(x, t)
    actual_dt = sampler.evaluate_dutlogtarget(x, t)

    np.testing.assert_allclose(
        actual_density, expected_log_density,
        rtol=1e-5, atol=1e-6,
    )
    np.testing.assert_allclose(
        actual_score, expected_score,
        rtol=1e-5, atol=1e-6,
    )
    np.testing.assert_allclose(
        actual_dt, expected_dt,
        rtol=1e-5, atol=1e-6,
    )

    def path_logpdf(z, time):
        temperature, _ = schedule(time)
        return sampler.Dcl.log_target_proposal(
            z, temperature
        )

    automatic_score = jax.vmap(
        jax.grad(path_logpdf, argnums=0),
        in_axes=(0, None),
    )(x, t)

    automatic_dt = jax.vmap(
        jax.grad(path_logpdf, argnums=1),
        in_axes=(0, None),
    )(x, t)

    np.testing.assert_allclose(
        actual_score, automatic_score,
        rtol=1e-5, atol=1e-6,
    )
    np.testing.assert_allclose(
        actual_dt, automatic_dt,
        rtol=1e-5, atol=1e-6,
    )


@pytest.mark.parametrize("reference", ["default", "configured"])
def test_initial_sampling_preserved(reference):
    _, _, dist0 = make_reference(reference)
    config = make_config()

    if reference == "configured":
        config["dist0"] = dist0

    sampler = LiouvilleFlow(
        config, make_target(), LinearSchedule()
    )

    key = jax.random.PRNGKey(2026)

    actual = sampler.distribution0(key, shape=(8,))
    expected = dist0.rvs(key, shape=(8,))

    assert actual.shape == (8, 2)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("kind", ["path", "posterior"])
def test_explicit_density_classes_preserved(kind):
    _, _, dist0 = make_reference("configured")
    target = make_target()

    if kind == "path":
        density = ExplicitPath(dist0, target)
    else:
        density = ExplicitPosterior(dist0, target)

    schedule = LinearSchedule()
    sampler = LiouvilleFlow(make_config(), density, schedule)

    assert sampler.Dcl is density

    x = evaluation_points()
    t = 0.4
    tau, dtau = schedule(t)

    expected_score = density.der_log_target_proposal(x, tau)

    if kind == "path":
        expected_dt = dtau * (
            jax.vmap(density.log_target)(x)
            - jax.vmap(density.log_initial)(x)
        )
    else:
        expected_dt = dtau * jax.vmap(density.log_likelihood)(x)

    np.testing.assert_allclose(
        sampler.evaluate_score(x, t),
        expected_score,
        rtol=1e-5, atol=1e-6,
    )
    np.testing.assert_allclose(
        sampler.evaluate_dutlogtarget(x, t),
        expected_dt,
        rtol=1e-5, atol=1e-6,
    )


@pytest.mark.parametrize("reference", ["default", "configured"])
@pytest.mark.parametrize("log_z", [-2.0, 0.0, 2.0])
def test_stationary_flow_normalization(
    reference, log_z, monkeypatch
):
    mean0, cov0, dist0 = make_reference(reference)

    config = make_config()

    if reference == "configured":
        config["dist0"] = dist0

    target = GaussianTarget(mean0, cov0, log_z)

    monkeypatch.setattr(
        "rmc.modules.lfis.NN_LiouvilleFlow",
        lambda config: ZeroFlow(),
    )
    monkeypatch.setattr(
        "rmc.modules.lfis.load_model",
        lambda model, root, name: model,
    )

    sampler = LiouvilleFlow(
        config, target, LinearSchedule()
    )

    sampler.tlst = [0.5, 1.0]

    paths, logw, logz = sampler.sample(
        8, True, jax.random.PRNGKey(2026)
    )

    np.testing.assert_array_equal(paths[-1], paths[0])
    np.testing.assert_allclose(logw, 0.0, atol=1e-6)
    np.testing.assert_allclose(logz, log_z, atol=2e-6)

    assert sampler.evaluation_counts["sampling"] == {
        "density": 16,
        "gradient": 16,
        "hvp": 0,
    }
