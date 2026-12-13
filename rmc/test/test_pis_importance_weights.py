"""Particlewise discrete path importance-weight tests for PIS."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmc.modules.pis import PathIntegralSampler


class DeterministicControl:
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


class GaussianTarget:
    def log_target(self, x):
        return -0.5 * jnp.sum(x**2) + 0.4


def make_sampler(dim, control):
    h = 0.125
    steps = 4

    return SimpleNamespace(
        d=dim,
        h=h,
        hsqrt=jnp.sqrt(h),
        T=steps,
        TT=h * steps,
        Dcl=GaussianTarget(),
        nnmodel=DeterministicControl(control),
        config={"nn_type": "time_embed"},
        evaluation_counts={
            "training": {"density": 0, "gradient": 0, "hvp": 0},
            "sampling": {"density": 0, "gradient": 0, "hvp": 0},
        },
    )


def reference_log_weights(sampler, paths):
    """Explicit Gaussian transition-density ratios."""
    terminal = paths[-1]

    log_target = jax.vmap(sampler.Dcl.log_target)(terminal)

    # Preserve the existing PIS normalization convention.
    log_reference = (
        -jnp.sum(terminal**2, axis=-1) / (2.0 * sampler.TT)
    )

    result = log_target - log_reference

    for k in range(sampler.T):
        t = (k + 1) * sampler.h
        drift = sampler.nnmodel(paths[k], t)

        residual_ref = paths[k + 1] - paths[k]
        residual_control = residual_ref - sampler.h * drift

        result += (
            jnp.sum(residual_control**2, axis=-1)
            - jnp.sum(residual_ref**2, axis=-1)
        ) / (2.0 * sampler.h)

    return result


def reference_paths(sampler, nsamples, key):
    """Euler trajectories without any importance-weight computation."""
    x = jnp.zeros((nsamples, sampler.d))
    paths = [x]

    for k in range(1, sampler.T + 1):
        key, subkey = jax.random.split(key)
        eta = jax.random.normal(subkey, x.shape)
        drift = sampler.nnmodel(x, k * sampler.h)

        x = x + sampler.h * drift + sampler.hsqrt * eta
        paths.append(x)

    return paths


@pytest.mark.parametrize("nsamples", [1, 2, 4, 8])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize(
    "control", ["zero", "constant", "state_dependent"]
)
def test_particlewise_importance_weights(nsamples, dim, control):
    sampler = make_sampler(dim, control)
    key = jax.random.PRNGKey(2026)

    paths, weights = PathIntegralSampler.sample(
        sampler, nsamples, key
    )

    expected_paths = reference_paths(sampler, nsamples, key)

    assert len(paths) == sampler.T + 1

    for actual, expected in zip(paths, expected_paths):
        assert actual.shape == (nsamples, dim)
        np.testing.assert_array_equal(actual, expected)

    assert sampler.evaluation_counts["sampling"] == {
        "density": nsamples,
        "gradient": 0,
        "hvp": 0,
    }

    assert weights.shape == (nsamples,), (
        f"Expected one weight per particle, got {weights.shape}"
    )

    expected = jnp.exp(reference_log_weights(sampler, paths))

    assert np.all(np.isfinite(np.asarray(weights)))

    np.testing.assert_allclose(
        weights,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )
