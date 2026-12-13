"""Regression tests for classical initialization and SMC reference paths."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmc.modules.sampler import SMC
from rmc.test.test_lfis_density_path import (
    ExplicitPath,
    ExplicitPosterior,
    GaussianTarget,
    gaussian_logpdf,
    gaussian_score,
    make_reference,
    make_target,
)
from rmc.test.test_smc_mutation_temperature import make_config
from rmc.test.test_smc_initialization import positions


N = 4
L = 3
SEED = 2026


@pytest.fixture(params=["default", "configured"])
def reference(request):
    return make_reference(request.param)


def configure(target, initial, stages=3, mutations=0):
    config = make_config(
        stages=stages,
        mutations=mutations,
        leapfrog_steps=L,
    )

    config.update({
        "seed": SEED,
        "density_cl": target,
        "initial_sampler_cl": initial,
        "ESS_thres": 0.0,
    })

    return config


def assert_close(actual, expected):
    np.testing.assert_allclose(
        actual, expected, rtol=1e-5, atol=3e-6
    )


def test_seeded_smc_initialization(reference):
    _, _, initial = reference
    target = make_target()

    sampler = SMC(
        N, 3, configure(target, initial)
    )

    key = jax.random.PRNGKey(SEED)
    _, subkey = jax.random.split(key)

    expected = initial.rvs(subkey, shape=(N,))
    actual = sampler.draw_initial_sample(key)

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "beta", [0.0, 0.25, 0.5, 0.75, 1.0]
)
def test_smc_geometric_density(reference, beta):
    mean0, cov0, initial = reference
    target = make_target()

    sampler = SMC(
        N, 3, configure(target, initial)
    )

    x = positions()

    expected = (
        (1.0 - beta) * gaussian_logpdf(x, mean0, cov0)
        + beta * (
            gaussian_logpdf(x, target.mean, target.cov)
            + target.log_z
        )
    )

    assert_close(
        sampler.D_cl.log_target_proposal(x, beta),
        expected,
    )

    assert_close(
        sampler.hmc_.D_cl.log_target_proposal(x, beta),
        expected,
    )


@pytest.mark.parametrize(
    "beta", [0.0, 0.25, 0.5, 0.75, 1.0]
)
def test_smc_geometric_score(reference, beta):
    mean0, cov0, initial = reference
    target = make_target()

    sampler = SMC(
        N, 3, configure(target, initial)
    )

    x = positions()

    expected = (
        (1.0 - beta) * gaussian_score(x, mean0, cov0)
        + beta * gaussian_score(
            x, target.mean, target.cov
        )
    )

    assert_close(
        sampler.D_cl.der_log_target_proposal(x, beta),
        expected,
    )

    assert_close(
        sampler.hmc_.D_cl.der_log_target_proposal(x, beta),
        expected,
    )


@pytest.mark.parametrize("constant", [-0.8, 0.0, 1.3])
@pytest.mark.parametrize("stages", [1, 3])
@pytest.mark.parametrize("mutations", [0, 2])
def test_matched_smc_normalization(
    reference, constant, stages, mutations
):
    mean0, cov0, initial = reference

    target = GaussianTarget(
        mean0, cov0, log_z=constant
    )

    config = configure(
        target, initial, stages, mutations
    )

    sampler = SMC(N, stages, config)

    observed_scores = []
    original_step = sampler.hmc_.step

    def checked_step(key, particles):
        actual = sampler.hmc_.D_cl.der_log_target_proposal(
            particles, sampler.hmc_.tempering
        )

        expected = gaussian_score(
            particles, mean0, cov0
        )

        observed_scores.append((actual, expected))

        return original_step(key, particles)

    sampler.hmc_.step = checked_step

    terminal = sampler.sample()

    assert terminal.shape == (N, 2)

    assert_close(sampler.log_z_estimate, constant)

    assert_close(
        sampler.logw,
        jnp.full((N,), constant - jnp.log(float(N))),
    )

    assert_close(
        jax.nn.softmax(sampler.logw),
        jnp.full((N,), 1.0 / N),
    )

    assert_close(sampler.ess, 1.0)

    assert len(observed_scores) == stages * mutations

    for actual, expected in observed_scores:
        assert_close(actual, expected)

    expected_gradient = 0

    if mutations:
        expected_gradient = (
            N * stages
            + N * stages * mutations * (L + 1)
        )

    assert sampler.evaluation_counts == {
        "density": 2 * N * stages * (1 + mutations),
        "gradient": expected_gradient,
    }

    if mutations == 0:
        key = jax.random.PRNGKey(SEED)
        _, subkey = jax.random.split(key)
        _, initial_key = jax.random.split(subkey)

        expected = initial.rvs(
            initial_key, shape=(N,)
        )

        np.testing.assert_array_equal(
            terminal, expected
        )


@pytest.mark.parametrize("stages", [1, 3])
def test_nonmatched_smc_importance_weights(
    reference, stages
):
    mean0, cov0, initial = reference
    target = make_target()

    sampler = SMC(
        N,
        stages,
        configure(target, initial, stages, 0),
    )

    terminal = sampler.sample()

    expected = (
        gaussian_logpdf(
            terminal, target.mean, target.cov
        )
        + target.log_z
        - gaussian_logpdf(terminal, mean0, cov0)
        - jnp.log(float(N))
    )

    assert_close(sampler.logw, expected)

    assert_close(
        sampler.log_z_estimate,
        jax.scipy.special.logsumexp(expected),
    )

    assert sampler.evaluation_counts == {
        "density": 2 * N * stages,
        "gradient": 0,
    }


def test_ordinary_smc_requires_density_reference():
    _, _, initial = make_reference("default")

    config = configure(
        make_target(), initial.rvs
    )

    with pytest.raises(
        ValueError, match="reference"
    ):
        SMC(N, 3, config)


@pytest.mark.parametrize("kind", ["path", "posterior"])
def test_embedded_reference_preserved(kind):
    _, _, initial = make_reference("configured")
    _, _, unrelated = make_reference("default")
    target = make_target()

    if kind == "path":
        density = ExplicitPath(initial, target)
    else:
        density = ExplicitPosterior(initial, target)

    config = configure(density, unrelated)

    sampler = SMC(N, 3, config)

    assert sampler.D_cl is density
    assert sampler.hmc_.D_cl is density

    key = jax.random.PRNGKey(SEED)
    _, subkey = jax.random.split(key)

    np.testing.assert_array_equal(
        sampler.draw_initial_sample(key),
        initial.rvs(subkey, shape=(N,)),
    )


def test_custom_tempering_preserved():
    config = make_config()

    density = config["density_cl"]

    sampler = SMC(N, 3, config)

    assert sampler.D_cl is density
    assert sampler.hmc_.D_cl is density


@pytest.fixture
def pipeline(monkeypatch):
    import importlib
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]

    monkeypatch.syspath_prepend(
        str(root / "meta_analysis")
    )

    return importlib.import_module("run_analysis")


def pipeline_config(method, configured=False):
    config = make_config(
        stages=3,
        mutations=0,
        leapfrog_steps=L,
    )

    del config["density_cl"]
    del config["initial_sampler_cl"]
    del config["tempering_fn"]

    config.update({
        "dim": 2,
        "nsamples": N,
        "sample_shape": [N, 2],
        "seed": SEED,
        "T": 3,
        "kernel_parameter": 0.7,
        "update_weight": 0.8,
    })

    if method == "svgd":
        config["maxiter"] = 1

    if configured:
        config["mean0"] = 0.4
        config["std0"] = 0.7

    return config


def expected_initial_samples(mean, std):
    key = jax.random.PRNGKey(SEED)
    _, subkey = jax.random.split(key)

    return jax.random.multivariate_normal(
        subkey,
        mean * jnp.ones((1, 2)),
        std**2 * jnp.eye(2).reshape(1, 2, 2),
        shape=(N,),
    )


@pytest.mark.parametrize("method", ["smc", "svgd"])
@pytest.mark.parametrize("configured", [False, True])
def test_pipeline_ordinary_initialization(
    pipeline, method, configured
):
    from rmc.modules.svgd import svgd_kernel_pure

    mean = 0.4 if configured else 0.0
    std = 0.7 if configured else 1.0

    mean0 = mean * jnp.ones(2)
    cov0 = std**2 * jnp.eye(2)

    target = GaussianTarget(
        mean0, cov0, log_z=0.4
    )

    config = pipeline_config(method, configured)

    sampler = (
        pipeline.construct_sampling_object_and_override_conf(
            method, config, target
        )
    )

    key = jax.random.PRNGKey(SEED)

    initial = sampler.draw_initial_sample(key)

    np.testing.assert_array_equal(
        initial,
        expected_initial_samples(mean, std),
    )

    if method == "smc":
        assert sampler.D_cl.target is target
        assert sampler.hmc_.D_cl is sampler.D_cl

        assert_close(
            sampler.D_cl.log_target_proposal(
                initial, 0.0
            ),
            gaussian_logpdf(initial, mean0, cov0),
        )

        sampler.sample()

        assert_close(sampler.log_z_estimate, 0.4)

        assert_close(
            jax.nn.softmax(sampler.logw),
            jnp.full((N,), 1.0 / N),
        )

    else:
        assert sampler.D_cl is target

        key = sampler.post_initialization(
            key, initial
        )

        score = gaussian_score(
            initial, mean0, cov0
        )

        kernel, derivative, _ = svgd_kernel_pure(
            initial, sampler.kpar, sampler.kpar0
        )

        gradient = (
            kernel @ score + derivative
        ) / N

        expected = (
            initial
            + sampler.step_size_ * gradient
            / (1e-6 + jnp.sqrt(gradient**2))
        )

        _, actual = sampler.step(key, initial)

        assert_close(actual, expected)

        assert_close(
            sampler.historical_grad,
            gradient**2,
        )

        assert sampler.evaluation_counts == {
            "density": 0,
            "gradient": N,
        }


@pytest.mark.parametrize("method", ["smc", "svgd"])
@pytest.mark.parametrize(
    "mean,std",
    [
        (0.0, 0.0),
        (0.0, -1.0),
        (0.0, float("inf")),
        (float("nan"), 1.0),
    ],
)
def test_pipeline_invalid_reference(
    pipeline, method, mean, std
):
    config = pipeline_config(method)

    config["mean0"] = mean
    config["std0"] = std

    with pytest.raises(
        ValueError, match="reference"
    ):
        pipeline.construct_sampling_object_and_override_conf(
            method, config, make_target()
        )


@pytest.mark.parametrize("method", ["smc", "svgd"])
@pytest.mark.parametrize("kind", ["path", "posterior"])
def test_pipeline_embedded_reference(
    pipeline, method, kind
):
    _, _, initial = make_reference("configured")

    if kind == "path":
        density = ExplicitPath(
            initial, make_target()
        )
    else:
        density = ExplicitPosterior(
            initial, make_target()
        )

    config = pipeline_config(
        method, configured=True
    )

    sampler = (
        pipeline.construct_sampling_object_and_override_conf(
            method, config, density
        )
    )

    assert sampler.D_cl is density

    key = jax.random.PRNGKey(SEED)
    _, subkey = jax.random.split(key)

    np.testing.assert_array_equal(
        sampler.draw_initial_sample(key),
        initial.rvs(subkey, shape=(N,)),
    )

    if method == "smc":
        assert sampler.hmc_.D_cl is density


def test_smc_preserves_caller_configuration():
    _, _, initial = make_reference("configured")

    target = make_target()

    config = configure(target, initial)
    original = config.copy()

    SMC(N, 3, config)

    assert config.keys() == original.keys()

    for name in config:
        assert config[name] is original[name]

    assert config["density_cl"] is target
    assert config["initial_sampler_cl"] is initial


@pytest.mark.parametrize(
    "target_name",
    ["iso_10D", "aniso_10D", "gmm_2D_9"],
)
@pytest.mark.parametrize(
    "method,mutations",
    [("smc", 0), ("smc", 2), ("svgd", None)],
)
@pytest.mark.parametrize("configured", [False, True])
def test_real_ordinary_benchmark(
    pipeline, target_name, method, mutations, configured
):
    from rmc.utils.density import GeometricDensityPath

    target = pipeline.build_density_class(target_name)

    dim = 2 if target_name == "gmm_2D_9" else 10

    n = 8
    stages = 3
    leapfrog = 2

    config = pipeline_config(method, configured)

    config.update({
        "dim": dim,
        "nsamples": n,
        "sample_shape": [n, dim],
        "maxiter": stages,
        "T": stages,
        "numleapfrog": leapfrog,
        "step_size": 0.01,
    })

    if method == "smc":
        config["numsteps"] = mutations

    sampler = (
        pipeline.construct_sampling_object_and_override_conf(
            method, config, target
        )
    )

    terminal = sampler.sample()

    assert terminal.shape == (n, dim)
    assert bool(jnp.all(jnp.isfinite(terminal)))

    expected_score = (
        target.der_log_target_proposal(terminal, None)
    )

    assert bool(jnp.all(jnp.isfinite(expected_score)))

    if method == "smc":
        assert isinstance(
            sampler.D_cl, GeometricDensityPath
        )

        assert sampler.D_cl.target is target
        assert sampler.hmc_.D_cl is sampler.D_cl

        assert_close(
            sampler.D_cl.log_target_proposal(
                terminal, 1.0
            ),
            target.log_target(terminal),
        )

        assert_close(
            sampler.D_cl.der_log_target_proposal(
                terminal, 1.0
            ),
            expected_score,
        )

        assert sampler.logw.shape == (n,)
        assert bool(jnp.all(jnp.isfinite(sampler.logw)))
        assert bool(jnp.isfinite(sampler.log_z_estimate))

        gradient_count = 0

        if mutations:
            gradient_count = (
                n * stages
                + n * stages * mutations * (leapfrog + 1)
            )

        assert sampler.evaluation_counts == {
            "density": 2 * n * stages * (1 + mutations),
            "gradient": gradient_count,
        }

    else:
        assert sampler.D_cl is target

        assert sampler.evaluation_counts == {
            "density": 0,
            "gradient": n * stages,
        }
