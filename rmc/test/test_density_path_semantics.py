"""Regression tests for terminal semantics of geometric density paths."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmc.modules.lfis import LiouvilleFlow
from rmc.modules.sampler import compute_energy_pure
from rmc.test.test_lfis_density_path import (
    ExplicitPath,
    evaluation_points,
    gaussian_logpdf,
    gaussian_score,
    make_config,
    make_reference,
    make_target,
)
from rmc.utils.schedule import LinearSchedule


@pytest.fixture(params=["default", "configured"])
def reference(request):
    return request.param


@pytest.fixture(params=["explicit", "lfis_adapter"])
def density_case(request, reference):
    mean0, cov0, dist0 = make_reference(reference)
    target = make_target()

    if request.param == "explicit":
        density = ExplicitPath(dist0, target)
    else:
        config = make_config()

        if reference == "configured":
            config["dist0"] = dist0

        sampler = LiouvilleFlow(
            config,
            target,
            LinearSchedule(),
        )

        density = sampler.Dcl

    return density, target, mean0, cov0


def test_default_log_density_is_terminal(density_case):
    density, target, _, _ = density_case
    x = evaluation_points()

    expected = gaussian_logpdf(
        x, target.mean, target.cov
    ) + target.log_z

    actual = jax.vmap(
        density.log_target_proposal
    )(x)

    explicit_terminal = jax.vmap(
        lambda z: density.log_target_proposal(z, 1.0)
    )(x)

    np.testing.assert_allclose(
        actual, expected, rtol=1e-5, atol=1e-6
    )

    np.testing.assert_allclose(
        actual, explicit_terminal,
        rtol=1e-5, atol=1e-6,
    )


def test_default_score_is_terminal(density_case):
    density, target, _, _ = density_case
    x = evaluation_points()

    expected = gaussian_score(
        x, target.mean, target.cov
    )

    actual = density.der_log_target_proposal(x)

    explicit_terminal = density.der_log_target_proposal(
        x, 1.0
    )

    automatic_score = jax.vmap(
        jax.grad(density.log_target_proposal)
    )(x)

    np.testing.assert_allclose(
        actual, expected, rtol=1e-5, atol=1e-6
    )

    np.testing.assert_allclose(
        actual, explicit_terminal,
        rtol=1e-5, atol=1e-6,
    )

    np.testing.assert_allclose(
        actual, automatic_score,
        rtol=1e-5, atol=1e-6,
    )


@pytest.mark.parametrize(
    "beta", [0.0, 0.25, 0.5, 0.75, 1.0]
)
def test_explicit_geometric_log_density(
    density_case, beta
):
    density, target, mean0, cov0 = density_case
    x = evaluation_points()

    initial = gaussian_logpdf(x, mean0, cov0)

    terminal = gaussian_logpdf(
        x, target.mean, target.cov
    ) + target.log_z

    expected = (
        (1.0 - beta) * initial + beta * terminal
    )

    actual = jax.vmap(
        lambda z: density.log_target_proposal(z, beta)
    )(x)

    np.testing.assert_allclose(
        actual, expected, rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize(
    "beta", [0.0, 0.25, 0.5, 0.75, 1.0]
)
def test_explicit_geometric_score(density_case, beta):
    density, target, mean0, cov0 = density_case
    x = evaluation_points()

    expected = (
        (1.0 - beta) * gaussian_score(x, mean0, cov0)
        + beta * gaussian_score(
            x, target.mean, target.cov
        )
    )

    actual = density.der_log_target_proposal(x, beta)

    automatic_score = jax.vmap(
        jax.grad(
            lambda z: density.log_target_proposal(z, beta)
        )
    )(x)

    np.testing.assert_allclose(
        actual, expected, rtol=1e-5, atol=1e-6
    )

    np.testing.assert_allclose(
        actual, automatic_score,
        rtol=1e-5, atol=1e-6,
    )


def test_untempered_hmc_energy(reference):
    _, _, dist0 = make_reference(reference)
    target = make_target()

    density = ExplicitPath(dist0, target)

    q = evaluation_points()

    momentum = jnp.array([
        [0.2, -0.4],
        [1.1, 0.3],
        [-0.6, 0.8],
    ])

    expected = (
        -gaussian_logpdf(
            q, target.mean, target.cov
        )
        - target.log_z
        + 0.5 * jnp.sum(momentum**2, axis=-1)
    )

    actual = compute_energy_pure(
        q, momentum, density, None
    )

    explicit_terminal = compute_energy_pure(
        q, momentum, density, 1.0
    )

    np.testing.assert_allclose(
        actual, expected, rtol=1e-5, atol=1e-6
    )

    np.testing.assert_allclose(
        actual, explicit_terminal,
        rtol=1e-5, atol=1e-6,
    )


def test_untempered_rwmh_transition(reference):
    from rmc.modules.sampler import RWMH
    from rmc.test.test_rwmh import make_config as rwmh_config

    _, _, dist0 = make_reference(reference)
    target = make_target()
    density = ExplicitPath(dist0, target)

    config = rwmh_config(
        chains=3,
        dimension=2,
        iterations=1,
        step_size=0.5,
        target=density,
    )

    sampler = RWMH(config)

    initial = evaluation_points()
    key = jax.random.PRNGKey(2026)

    key = sampler.post_initialization(key, initial)

    initial_logp = (
        gaussian_logpdf(initial, target.mean, target.cov)
        + target.log_z
    )

    _, noise_key, accept_key = jax.random.split(key, 3)

    proposal = initial + config["step_size"] * jax.random.normal(
        noise_key, shape=initial.shape
    )

    proposal_logp = (
        gaussian_logpdf(proposal, target.mean, target.cov)
        + target.log_z
    )

    log_uniform = jnp.log(
        jax.random.uniform(accept_key, shape=(3,))
    )

    accept = log_uniform < jnp.minimum(
        0.0, proposal_logp - initial_logp
    )

    expected_states = jnp.where(
        accept[:, None], proposal, initial
    )

    expected_logp = jnp.where(
        accept, proposal_logp, initial_logp
    )

    cached_initial = sampler.logp_.copy()

    _, actual = sampler.step(key, initial)

    np.testing.assert_allclose(
        cached_initial,
        initial_logp,
        rtol=1e-5,
        atol=1e-6,
    )

    np.testing.assert_allclose(
        actual,
        expected_states,
        rtol=1e-5,
        atol=1e-6,
    )

    np.testing.assert_allclose(
        sampler.logp_,
        expected_logp,
        rtol=1e-5,
        atol=1e-6,
    )

    assert int(sampler.acceptances) == int(jnp.sum(accept))

    assert sampler.evaluation_counts == {
        "density": 6,
        "gradient": 0,
    }


def test_untempered_svgd_transition(reference):
    from rmc.modules.svgd import SVGD, svgd_kernel_pure

    _, _, dist0 = make_reference(reference)
    target = make_target()
    density = ExplicitPath(dist0, target)

    config = {
        "seed": 2026,
        "sample_shape": (3, 2),
        "maxiter": 1,
        "step_size": 0.01,
        "log_freq": 10,
        "density_cl": density,
        "kernel_parameter": 1.0,
        "update_weight": 0.9,
    }

    sampler = SVGD(3, config)

    initial = evaluation_points()
    key = jax.random.PRNGKey(2026)

    sampler.post_initialization(key, initial)

    score = gaussian_score(
        initial, target.mean, target.cov
    )

    kxy, dxkxy, _ = svgd_kernel_pure(
        initial, 1.0, 1.0
    )

    gradient = (kxy @ score + dxkxy) / 3

    expected_history = gradient**2

    expected_states = (
        initial
        + config["step_size"] * gradient
        / (1e-6 + jnp.sqrt(expected_history))
    )

    _, actual = sampler.step(key, initial)

    np.testing.assert_allclose(
        sampler.historical_grad,
        expected_history,
        rtol=1e-5,
        atol=1e-7,
    )

    np.testing.assert_allclose(
        actual,
        expected_states,
        rtol=1e-5,
        atol=1e-7,
    )

    assert sampler.evaluation_counts == {
        "density": 0,
        "gradient": 3,
    }


@pytest.mark.parametrize("method", ["hmc", "svgd"])
def test_meta_analysis_funnel_terminal_objective(
    method, monkeypatch
):
    import importlib
    import json
    from pathlib import Path

    from rmc.modules.svgd import svgd_kernel_pure

    root = Path(__file__).resolve().parents[2]
    meta = root / "meta_analysis"

    monkeypatch.syspath_prepend(str(meta))

    pipeline = importlib.import_module("run_analysis")
    targets = importlib.import_module("density_targets")

    target = targets.build_density_class("funnel")

    config_path = (
        meta / method / "configs" / "config_funnel.json"
    )

    config = json.loads(config_path.read_text())

    config.update({
        "seed": 2026,
        "nsamples": 3,
        "sample_shape": [3, 10],
        "maxiter": 1,
    })

    sampler = pipeline.construct_sampling_object_and_override_conf(
        method, config, target
    )

    assert sampler.D_cl is target
    assert sampler.tempering is None

    u = jnp.array([-2.0, 0.0, 2.0])
    v = jnp.linspace(-0.4, 0.4, 27).reshape(3, 9)
    x = jnp.concatenate([u[:, None], v], axis=1)

    inv_variance = jnp.exp(-u)

    expected_logp = (
        -0.5 * jnp.log(18.0 * jnp.pi)
        -0.5 * u**2 / 9.0
        -4.5 * jnp.log(2.0 * jnp.pi)
        -4.5 * u
        -0.5 * inv_variance * jnp.sum(v**2, axis=1)
    )

    expected_score_u = (
        -u / 9.0
        -4.5
        +0.5 * inv_variance * jnp.sum(v**2, axis=1)
    )

    expected_score_v = -inv_variance[:, None] * v

    expected_score = jnp.concatenate(
        [expected_score_u[:, None], expected_score_v],
        axis=1,
    )

    np.testing.assert_allclose(
        sampler.D_cl.log_target_proposal(x),
        expected_logp,
        rtol=1e-5,
        atol=1e-6,
    )

    np.testing.assert_allclose(
        sampler.D_cl.der_log_target_proposal(x),
        expected_score,
        rtol=1e-5,
        atol=1e-6,
    )

    if method == "hmc":
        momentum = jnp.full_like(x, 0.2)

        expected_energy = (
            -expected_logp
            +0.5 * jnp.sum(momentum**2, axis=1)
        )

        actual_energy = compute_energy_pure(
            x, momentum, sampler.D_cl, sampler.tempering
        )

        np.testing.assert_allclose(
            actual_energy,
            expected_energy,
            rtol=1e-5,
            atol=1e-6,
        )

    else:
        key = jax.random.PRNGKey(2026)

        sampler.post_initialization(key, x)

        kxy, dxkxy, _ = svgd_kernel_pure(
            x, sampler.kpar, sampler.kpar0
        )

        gradient = (kxy @ expected_score + dxkxy) / 3

        expected_history = gradient**2

        expected_states = (
            x + sampler.step_size_ * gradient
            / (1e-6 + jnp.sqrt(expected_history))
        )

        _, actual_states = sampler.step(key, x)

        np.testing.assert_allclose(
            sampler.historical_grad,
            expected_history,
            rtol=1e-5,
            atol=1e-7,
        )

        np.testing.assert_allclose(
            actual_states,
            expected_states,
            rtol=1e-5,
            atol=1e-7,
        )
