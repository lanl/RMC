"""Analytical regression tests for Bayesian posterior semantics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmc.modules.lfis import LiouvilleFlow
from rmc.utils.density import LinearRegressionDensity
from rmc.utils.schedule import LinearSchedule, CosineSchedule
from rmc.test.test_lfis_density_path import (
    gaussian_logpdf,
    make_config,
    evaluation_points,
)


M0 = jnp.array([0.3, -0.6])
STD0 = jnp.array([0.8, 1.3])
C0 = jnp.diag(STD0**2)

A = jnp.array([
    [1.0, 0.5],
    [-0.4, 1.2],
    [0.7, -0.8],
])

Y = jnp.array([0.4, -1.1, 0.8])
SIGMA = 0.7

BETAS = [0.0, 0.25, 0.5, 0.75, 1.0]


@pytest.fixture
def posterior():
    return LinearRegressionDensity(
        dim=2,
        data_x=A,
        data_y=Y,
        stddev=SIGMA,
        mean_prior=M0.reshape(1, 2),
        stddev_prior=STD0.reshape(1, 2),
    )


@pytest.fixture(params=[1, 3])
def points(request):
    return evaluation_points()[:request.param]


def analytical_prior(x):
    return gaussian_logpdf(x, M0, C0)


def analytical_likelihood(x):
    residual = Y - x @ A.T

    return -0.5 * (
        jnp.sum(residual**2, axis=-1) / SIGMA**2
        + Y.size * jnp.log(2.0 * jnp.pi * SIGMA**2)
    )


def analytical_score(x, beta=1.0):
    prior_score = -(x - M0) / STD0**2

    likelihood_score = (
        (Y - x @ A.T) @ A / SIGMA**2
    )

    return prior_score + beta * likelihood_score


def assert_close(actual, expected):
    np.testing.assert_allclose(
        actual, expected, rtol=1e-5, atol=2e-6
    )


def test_direct_terminal_density(posterior, points):
    expected = (
        analytical_prior(points)
        + analytical_likelihood(points)
    )

    actual = jax.vmap(posterior.log_target)(points)

    assert_close(actual, expected)

    assert_close(
        actual,
        jax.vmap(
            lambda x: posterior.log_target_proposal(x, 1.0)
        )(points),
    )


def test_direct_terminal_score(posterior, points):
    actual = jax.vmap(
        jax.grad(posterior.log_target)
    )(points)

    expected = analytical_score(points)

    assert_close(actual, expected)

    assert_close(
        actual,
        posterior.der_log_target_proposal(points, 1.0),
    )


def test_analytical_normalization_identity(posterior, points):
    precision = (
        jnp.linalg.inv(C0)
        + A.T @ A / SIGMA**2
    )

    covariance = jnp.linalg.inv(precision)

    mean = covariance @ (
        jnp.linalg.solve(C0, M0)
        + A.T @ Y / SIGMA**2
    )

    marginal_covariance = (
        SIGMA**2 * jnp.eye(Y.size)
        + A @ C0 @ A.T
    )

    expected_log_z = gaussian_logpdf(
        Y, A @ M0, marginal_covariance
    )

    normalized_logp = gaussian_logpdf(
        points, mean, covariance
    )

    actual_logp = jax.vmap(
        posterior.log_target
    )(points)

    actual_log_z = actual_logp - normalized_logp

    assert_close(
        actual_log_z,
        jnp.full((points.shape[0],), expected_log_z),
    )


@pytest.mark.parametrize("beta", BETAS)
def test_explicit_posterior_density(posterior, beta):
    x = evaluation_points()

    expected = (
        analytical_prior(x)
        + beta * analytical_likelihood(x)
    )

    actual = jax.vmap(
        lambda z: posterior.log_target_proposal(z, beta)
    )(x)

    assert_close(actual, expected)


@pytest.mark.parametrize("beta", BETAS)
def test_explicit_posterior_score(posterior, beta):
    x = evaluation_points()

    expected = analytical_score(x, beta)

    actual = posterior.der_log_target_proposal(
        x, beta
    )

    automatic_score = jax.vmap(
        jax.grad(
            lambda z: posterior.log_target_proposal(z, beta)
        )
    )(x)

    assert_close(actual, expected)
    assert_close(actual, automatic_score)


def test_default_proposal(posterior, points):
    expected_logp = (
        analytical_prior(points)
        + analytical_likelihood(points)
    )

    actual_logp = jax.vmap(
        posterior.log_target_proposal
    )(points)

    assert_close(actual_logp, expected_logp)

    assert_close(
        posterior.der_log_target_proposal(points),
        analytical_score(points),
    )


@pytest.mark.parametrize(
    "schedule_cls", [LinearSchedule, CosineSchedule]
)
@pytest.mark.parametrize("t", BETAS)
def test_lfis_posterior_derivatives(
    posterior, schedule_cls, t
):
    schedule = schedule_cls()

    sampler = LiouvilleFlow(
        make_config(), posterior, schedule
    )

    assert sampler.Dcl is posterior

    x = evaluation_points()
    beta, dbeta = schedule(t)

    expected_score = analytical_score(x, beta)

    expected_dt = (
        dbeta * analytical_likelihood(x)
    )

    assert_close(
        sampler.evaluate_score(x, t),
        expected_score,
    )

    assert_close(
        sampler.evaluate_dutlogtarget(x, t),
        expected_dt,
    )

    def path_logpdf(z, time):
        temperature, _ = schedule(time)

        return posterior.log_target_proposal(
            z, temperature
        )

    automatic_dt = jax.vmap(
        jax.grad(path_logpdf, argnums=1),
        in_axes=(0, None),
    )(x, t)

    assert_close(automatic_dt, expected_dt)


from rmc.utils.density import LogDensityPosterior
from rmc.utils.packed_distributions import PackedMultivariateNormal


class ConstantLikelihoodPosterior(LogDensityPosterior):
    def __init__(self, variance, constant):
        self.variance = variance
        self.constant = constant

        self.prior = PackedMultivariateNormal(
            jnp.zeros((1, 2)),
            variance * jnp.eye(2).reshape(1, 2, 2),
        )

    def log_prior(self, x):
        return self.prior.log_pdf(x).squeeze()

    def log_likelihood(self, x):
        return jnp.full(x.shape[:-1], self.constant)


@pytest.fixture(params=["pis", "dds_f", "dds_u"])
def matched_sampler(request):
    from rmc.test.test_log_z_api import make_pis
    from rmc.test.test_dds_log_z import make_sampler

    method = request.param

    if method == "pis":
        sampler, _ = make_pis(control="zero")
        variance = sampler.TT
    else:
        parameterization = method.split("_")[1]
        sampler = make_sampler(parameterization)
        variance = sampler.sigmaSQ

    return method, sampler, variance


@pytest.mark.parametrize("constant", [-0.8, 0.0, 1.3])
@pytest.mark.parametrize("nsamples", [1, 8])
def test_posterior_importance_weights(
    matched_sampler, constant, nsamples
):
    method, sampler, variance = matched_sampler

    sampler.Dcl = ConstantLikelihoodPosterior(
        variance, constant
    )

    paths, log_weights = sampler.sample(
        nsamples,
        jax.random.PRNGKey(2026),
        return_log_weights=True,
    )

    assert paths[-1].shape == (nsamples, 2)
    assert log_weights.shape == (nsamples,)

    np.testing.assert_allclose(
        log_weights,
        constant,
        rtol=0,
        atol=2e-6,
    )

    np.testing.assert_allclose(
        sampler.log_z_estimate,
        constant,
        rtol=0,
        atol=2e-6,
    )

    assert sampler.evaluation_counts["sampling"] == {
        "density": nsamples,
        "gradient": 0,
        "hvp": 0,
    }


@pytest.mark.parametrize("constant", [-0.8, 0.0, 1.3])
@pytest.mark.parametrize("nsamples", [1, 8])
def test_posterior_training_loss(
    matched_sampler, constant, nsamples
):
    method, sampler, variance = matched_sampler

    sampler.Dcl = ConstantLikelihoodPosterior(
        variance, constant
    )

    key, initial_key = jax.random.split(
        jax.random.PRNGKey(2026)
    )

    if method == "pis":
        initial = jnp.zeros((nsamples, 2))

        expected = (
            0.5 * sampler.d
            * jnp.log(2.0 * jnp.pi * sampler.TT)
            - constant
        )
    else:
        initial = sampler.ref_process.rvs(
            initial_key, shape=(nsamples,)
        )

        expected = -constant

    actual = sampler.compute_loss(
        sampler.nnmodel,
        initial,
        jnp.zeros(nsamples),
        key,
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=2e-6,
    )


class DirectGaussianTerminal:
    def __init__(self, variance, constant):
        self.variance = variance
        self.constant = constant

    def log_target(self, x):
        return (
            -0.5 * jnp.sum(x**2, axis=-1) / self.variance
            -0.5 * x.shape[-1]
            * jnp.log(2.0 * jnp.pi * self.variance)
            + self.constant
        )


@pytest.mark.parametrize("constant", [-0.8, 0.0, 1.3])
def test_rou_posterior_weights(constant):
    from rmc.modules.rou import ReverseOUSampler
    from rmc.test.test_rou import build_config

    variance = 1.0

    posterior = ConstantLikelihoodPosterior(
        variance, constant
    )

    reference = DirectGaussianTerminal(
        variance, constant
    )

    sampler = ReverseOUSampler(
        build_config(),
        posterior,
        0.05,
        8,
        lambda s: 0.6 + 0.0 * s,
        lambda s: 0.9 + 0.0 * s,
    )

    reference_sampler = ReverseOUSampler(
        build_config(),
        reference,
        0.05,
        8,
        lambda s: 0.6 + 0.0 * s,
        lambda s: 0.9 + 0.0 * s,
    )

    reference_sampler.nnmodel = sampler.nnmodel

    key = jax.random.PRNGKey(2026)

    x, logw, diagnostics = (
        sampler.generate_weighted_endpoints(8, key)
    )

    expected_x, expected_logw, expected_diagnostics = (
        reference_sampler.generate_weighted_endpoints(8, key)
    )

    np.testing.assert_array_equal(x, expected_x)

    assert_close(logw, expected_logw)

    for name in (
        "weights",
        "ess",
        "ess_fraction",
        "max_weight",
        "log_weight_std",
    ):
        assert_close(
            diagnostics[name],
            expected_diagnostics[name],
        )


@pytest.mark.parametrize("beta", [0.0, 0.4, 1.0])
def test_meta_analysis_logistic_posterior(beta, monkeypatch):
    import importlib
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "meta_analysis"))

    targets = importlib.import_module("density_targets")

    labels = jnp.array([0.0, 1.0, 1.0])

    target = targets.LogisticRegDensity(
        2,
        A,
        labels,
        SIGMA,
        M0.reshape(1, 2),
        STD0.reshape(1, 2),
    )

    def log_likelihood(x):
        probability = jax.nn.sigmoid(A @ x)

        return jnp.sum(
            labels * jnp.log(probability + 1e-6)
            + (1.0 - labels)
            * jnp.log(1.0 - probability + 1e-6)
        )

    def log_terminal(x):
        return analytical_prior(x) + log_likelihood(x)

    def log_tempered(x):
        return analytical_prior(x) + beta * log_likelihood(x)

    x = evaluation_points()

    assert_close(
        jax.vmap(target.log_likelihood)(x),
        jax.vmap(log_likelihood)(x),
    )

    assert_close(
        jax.vmap(target.log_target)(x),
        jax.vmap(log_terminal)(x),
    )

    assert_close(
        jax.vmap(target.log_target_proposal)(x),
        jax.vmap(log_terminal)(x),
    )

    assert_close(
        jax.vmap(
            lambda z: target.log_target_proposal(z, beta)
        )(x),
        jax.vmap(log_tempered)(x),
    )

    assert_close(
        target.der_log_target_proposal(x, beta),
        jax.vmap(jax.grad(log_tempered))(x),
    )

    sampler = LiouvilleFlow(
        make_config(), target, LinearSchedule()
    )

    assert_close(
        sampler.evaluate_dutlogtarget(x, beta),
        jax.vmap(log_likelihood)(x),
    )
