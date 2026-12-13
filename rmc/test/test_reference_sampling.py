"""Direct iid reference sampling for meta-analysis targets."""

import importlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest


SEED = 2026
REFERENCE_TAG = 0x524546


@pytest.fixture
def modules(monkeypatch):
    root = Path(__file__).resolve().parents[2]

    monkeypatch.syspath_prepend(
        str(root / "meta_analysis")
    )

    targets = importlib.import_module("density_targets")
    metrics = importlib.import_module("run_metrics")

    return targets, metrics


def make_target(targets, kind):
    if kind == "iso":
        return targets.NormND(
            jnp.zeros((1, 3)),
            jnp.eye(3).reshape(1, 3, 3),
        )

    if kind == "aniso":
        mean = jnp.array([[0.5, -0.7]])

        covariance = jnp.array([
            [1.5, 0.2],
            [0.2, 0.8],
        ]).reshape(1, 2, 2)

        return targets.NormND(mean, covariance)

    if kind == "funnel":
        return targets.FunnelDensity(
            dim=5,
            x0_stddev=2.0,
            initial_mean=jnp.full((1, 5), 1.5),
            initial_cov=(
                0.25 * jnp.eye(5).reshape(1, 5, 5)
            ),
        )

    if kind == "mixture":
        return targets.NormMix2D(
            means=jnp.array([
                [-3.0, 0.0],
                [0.0, 3.0],
                [3.0, -3.0],
            ]),
            sigma2=0.16,
            weights=jnp.array([1.0, 3.0, 0.0]),
            eps=0.25,
        )

    raise ValueError(kind)


KINDS = ["iso", "aniso", "funnel", "mixture"]


def reference_key(seed):
    return jax.random.fold_in(
        jax.random.key(seed),
        REFERENCE_TAG,
    )


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [1, 8, 64])
def test_reference_shape(modules, kind, n):
    targets, metrics = modules

    target = make_target(targets, kind)

    samples = metrics.generate_reference_samples(
        target, n, seed=SEED
    )

    assert samples.shape == (n, target.dim)
    assert bool(jnp.all(jnp.isfinite(samples)))


@pytest.mark.parametrize("kind", KINDS)
def test_reference_reproducibility(modules, kind):
    targets, metrics = modules
    target = make_target(targets, kind)

    first = metrics.generate_reference_samples(
        target, 16, seed=SEED
    )

    second = metrics.generate_reference_samples(
        target, 16, seed=SEED
    )

    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("kind", KINDS)
def test_reference_different_seeds(modules, kind):
    targets, metrics = modules
    target = make_target(targets, kind)

    first = metrics.generate_reference_samples(
        target, 16, seed=SEED
    )

    second = metrics.generate_reference_samples(
        target, 16, seed=SEED + 1
    )

    assert not np.array_equal(first, second)


@pytest.mark.parametrize("kind", ["iso", "aniso"])
def test_gaussian_reference_construction(modules, kind):
    targets, metrics = modules
    target = make_target(targets, kind)

    actual = metrics.generate_reference_samples(
        target, 16, seed=SEED
    )

    distribution = target.nD_distribution

    expected = jax.random.multivariate_normal(
        reference_key(SEED),
        distribution.mean,
        distribution.cov,
        shape=(16,),
    )

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("n", [1, 16])
@pytest.mark.parametrize("std", [2.0, 3.0])
def test_funnel_conditional_construction(
    modules, n, std
):
    targets, metrics = modules

    target = targets.FunnelDensity(
        dim=5,
        x0_stddev=std,
        initial_mean=jnp.full((1, 5), 1.5),
        initial_cov=(
            0.25 * jnp.eye(5).reshape(1, 5, 5)
        ),
    )

    actual = metrics.generate_reference_samples(
        target, n, seed=SEED
    )

    key0, key_rest = jax.random.split(
        reference_key(SEED)
    )

    z0 = jax.random.normal(key0, (n, 1))
    zrest = jax.random.normal(key_rest, (n, 4))

    x0 = std * z0
    xrest = jnp.exp(0.5 * x0) * zrest

    expected = jnp.concatenate(
        (x0, xrest), axis=-1
    )

    np.testing.assert_allclose(
        actual, expected, rtol=1e-6, atol=1e-6
    )

    standardized = jnp.concatenate(
        (
            actual[:, :1] / std,
            actual[:, 1:]
            * jnp.exp(-0.5 * actual[:, :1]),
        ),
        axis=-1,
    )

    np.testing.assert_allclose(
        standardized,
        jnp.concatenate((z0, zrest), axis=-1),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("n", [1, 64])
@pytest.mark.parametrize("eps", [0.25, 1e-12])
def test_mixture_categorical_construction(
    modules, n, eps
):
    targets, metrics = modules

    means = jnp.array([
        [-3.0, 0.0],
        [0.0, 3.0],
        [3.0, -3.0],
    ])

    weights = jnp.array([1.0, 3.0, 0.0])
    variance = 0.16

    target = targets.NormMix2D(
        means=means,
        sigma2=variance,
        weights=weights,
        eps=eps,
    )

    actual = metrics.generate_reference_samples(
        target, n, seed=SEED
    )

    key_mode, key_noise = jax.random.split(
        reference_key(SEED)
    )

    logits = jnp.log(weights + eps)

    indices = jax.random.categorical(
        key_mode,
        logits,
        shape=(n,),
    )

    noise = jax.random.normal(
        key_noise, (n, 2)
    )

    expected = (
        means[indices] + jnp.sqrt(variance) * noise
    )

    np.testing.assert_allclose(
        actual, expected, rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("n", [0, -1, 2.5])
def test_invalid_reference_count(modules, n):
    targets, metrics = modules
    target = make_target(targets, "iso")

    with pytest.raises(
        ValueError, match="sample"
    ):
        metrics.generate_reference_samples(
            target, n, seed=SEED
        )


def test_unsupported_reference_target(modules):
    _, metrics = modules

    class UnsupportedTarget:
        pass

    with pytest.raises(NotImplementedError):
        metrics.generate_reference_samples(
            UnsupportedTarget(), 8, seed=SEED
        )


STATISTICAL_N = 32768
MEAN_TOL = 0.025
COV_TOL = 0.035
MODE_TOL = 0.012


def assert_standard_gaussian_moments(samples):
    samples = np.asarray(samples)

    mean = samples.mean(axis=0)
    covariance = np.cov(samples, rowvar=False)

    mean_error = np.max(np.abs(mean))

    covariance_error = np.max(
        np.abs(covariance - np.eye(samples.shape[1]))
    )

    assert mean_error <= MEAN_TOL, mean_error
    assert covariance_error <= COV_TOL, covariance_error


@pytest.mark.parametrize(
    "name", ["iso_10D", "aniso_10D"]
)
def test_benchmark_gaussian_distribution(modules, name):
    targets, metrics = modules

    target = targets.build_density_class(name)

    samples = metrics.generate_reference_samples(
        target,
        STATISTICAL_N,
        seed=SEED,
    )

    distribution = target.nD_distribution

    mean = np.asarray(distribution.mean).reshape(-1)
    covariance = np.asarray(distribution.cov).reshape(
        target.dim, target.dim
    )

    cholesky = np.linalg.cholesky(covariance)

    whitened = np.linalg.solve(
        cholesky,
        (np.asarray(samples) - mean).T,
    ).T

    assert_standard_gaussian_moments(whitened)


def test_benchmark_funnel_distribution(modules):
    targets, metrics = modules

    target = targets.build_density_class("funnel")

    samples = metrics.generate_reference_samples(
        target,
        STATISTICAL_N,
        seed=SEED,
    )

    samples = np.asarray(samples)

    standardized = np.concatenate(
        (
            samples[:, :1] / target.x0_stddev,
            samples[:, 1:]
            * np.exp(-0.5 * samples[:, :1]),
        ),
        axis=-1,
    )

    assert_standard_gaussian_moments(standardized)


@pytest.mark.parametrize(
    "kind", ["benchmark", "nonuniform"]
)
def test_mixture_distribution(modules, kind):
    targets, metrics = modules

    if kind == "benchmark":
        target = targets.build_density_class("gmm_2D_9")
    else:
        target = make_target(targets, "mixture")

    samples = metrics.generate_reference_samples(
        target,
        STATISTICAL_N,
        seed=SEED,
    )

    samples = np.asarray(samples)
    means = np.asarray(target.means)

    distances = np.sum(
        (
            samples[:, None, :]
            - means[None, :, :]
        )**2,
        axis=-1,
    )

    indices = np.argmin(distances, axis=-1)

    observed_probabilities = (
        np.bincount(indices, minlength=target.nmix)
        / STATISTICAL_N
    )

    expected_probabilities = np.asarray(
        jax.nn.softmax(target.logweights)
    )

    probability_error = np.max(
        np.abs(
            observed_probabilities
            - expected_probabilities
        )
    )

    assert probability_error <= MODE_TOL, probability_error

    standardized = (
        samples - means[indices]
    ) / np.sqrt(target.sigma2)

    assert_standard_gaussian_moments(standardized)


@pytest.mark.parametrize(
    "configured_seed", [None, 713]
)
def test_metric_pipeline_reference_seed(
    modules, configured_seed, monkeypatch, tmp_path
):
    import sys
    from types import SimpleNamespace

    targets, metrics = modules

    name = "iso_10D"
    n = 8

    target = targets.build_density_class(name)

    output = tmp_path / "out"
    target_output = output / name
    target_output.mkdir(parents=True)

    generated = np.zeros((n, target.dim))

    np.save(
        target_output / f"samples_{name}.npy",
        generated,
    )

    config = SimpleNamespace(
        targets=[name],
        path_configs=tmp_path / "configs",
        path_out=output,
    )

    sampler_config = {
        "seed": SEED,
        "nsamples": 999,
    }

    if configured_seed is not None:
        sampler_config["reference_seed"] = configured_seed

    expected_seed = (
        0 if configured_seed is None else configured_seed
    )

    monkeypatch.setattr(
        metrics, "load_ConfigMA", lambda path: config
    )

    monkeypatch.setattr(
        metrics, "load_json",
        lambda path: sampler_config.copy(),
    )

    monkeypatch.setattr(
        metrics, "build_density_class",
        lambda name: target,
    )

    calls = []

    def generate_reference(density, nsamples, seed=0):
        calls.append((density, nsamples, seed))
        return jnp.ones((nsamples, target.dim))

    monkeypatch.setattr(
        metrics,
        "generate_reference_samples",
        generate_reference,
    )

    def compute_metrics(samples, reference):
        assert samples.shape == (n, target.dim)
        assert reference.shape == samples.shape
        return {}

    monkeypatch.setattr(
        metrics, "compute_metrics", compute_metrics
    )

    monkeypatch.setattr(
        metrics,
        "compute_logdensity_metrics",
        lambda *args: {},
    )

    monkeypatch.setattr(
        metrics,
        "save_eval_metrics",
        lambda *args: None,
    )

    monkeypatch.setattr(
        sys, "argv", ["run_metrics.py", "unused.json"]
    )

    metrics.main()

    assert calls == [(target, n, expected_seed)]


@pytest.mark.parametrize(
    "name",
    ["iso_10D", "aniso_10D", "funnel", "gmm_2D_9"],
)
def test_reference_metric_integration(
    modules, name, monkeypatch
):
    targets, metrics = modules

    target = targets.build_density_class(name)

    n = 16

    samples = metrics.generate_reference_samples(
        target, n, seed=SEED
    )

    reference = metrics.generate_reference_samples(
        target, n, seed=SEED + 1
    )

    assert samples.shape == reference.shape
    assert samples.shape == (n, target.dim)
    assert not np.array_equal(samples, reference)

    # Sinkhorn convergence is audited separately. Keep all other
    # metric calculations real and verify reference forwarding.
    sinkhorn_calls = []

    def sinkhorn_probe(x, y):
        sinkhorn_calls.append((x, y))
        return jnp.asarray(0.0)

    monkeypatch.setattr(
        metrics, 'sinkhorn_divergence', sinkhorn_probe
    )

    distributional = metrics.compute_metrics(
        samples, reference
    )

    assert len(sinkhorn_calls) == 1
    np.testing.assert_array_equal(
        sinkhorn_calls[0][0], samples
    )
    np.testing.assert_array_equal(
        sinkhorn_calls[0][1], reference
    )

    assert set(distributional) == {
        "mean_error",
        "second_moment_error",
        "mmd",
        "wasserstein",
        "sinkhorn",
    }

    density = metrics.compute_logdensity_metrics(
        samples, reference, target
    )

    assert set(density) == {
        "logd_generated_mean",
        "logd_signed_difference",
        "logd_absolute_error",
    }

    for value in distributional.values():
        assert np.all(np.isfinite(np.asarray(value)))

    for value in density.values():
        assert np.all(np.isfinite(np.asarray(value)))

    np.testing.assert_allclose(
        density["logd_generated_mean"],
        jnp.mean(target.log_target(samples)),
        rtol=1e-5,
        atol=1e-5,
    )

    np.testing.assert_allclose(
        density["logd_absolute_error"],
        jnp.abs(density["logd_signed_difference"]),
        rtol=1e-5,
        atol=1e-5,
    )


def test_reference_multimodal_metric_integration(modules):
    targets, metrics = modules

    target = targets.build_density_class("gmm_2D_9")

    samples = metrics.generate_reference_samples(
        target, 64, seed=SEED
    )

    reference = metrics.generate_reference_samples(
        target, 64, seed=SEED + 1
    )

    results = metrics.compute_multimodal_metrics(
        samples,
        reference,
        target.means,
        np.sqrt(target.sigma2),
    )

    assert set(results) == {
        "probabilities",
        "tv",
        "coverage",
        "outside_mass",
    }

    for value in results.values():
        assert np.all(np.isfinite(np.asarray(value)))

    probabilities = np.asarray(results["probabilities"])

    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    for name in ("tv", "coverage", "outside_mass"):
        value = float(results[name])
        assert 0.0 <= value <= 1.0 + 1e-6
