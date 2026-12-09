"""Mathematical regression tests for LFIS normalization."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmc.modules.lfis import LiouvilleFlow
from rmc.test.test_lfis_evaluation_counts import (
    ZeroFlow,
    make_lfis_fake,
)


@pytest.mark.parametrize("n", [1, 4, 16])
def test_constant_weighted_expectation(n):
    result = LiouvilleFlow.evaluate_dutlogtarget_mean(
        None,
        None,
        0.5,
        jnp.zeros(n),
        dutlt=jnp.full(n, 2.0),
    )

    np.testing.assert_allclose(result, 2.0, atol=1e-6)


def test_nonuniform_weighted_expectation():
    result = LiouvilleFlow.evaluate_dutlogtarget_mean(
        None,
        None,
        0.5,
        jnp.log(jnp.array([1.0, 3.0])),
        dutlt=jnp.array([2.0, 6.0]),
    )

    np.testing.assert_allclose(result, 5.0, atol=1e-6)


@pytest.mark.parametrize("offset", [-1000.0, 0.0, 1000.0])
def test_weighted_expectation_log_weight_shift(offset):
    result = LiouvilleFlow.evaluate_dutlogtarget_mean(
        None,
        None,
        0.5,
        jnp.log(jnp.array([1.0, 3.0])) + offset,
        dutlt=jnp.array([2.0, 6.0]),
    )

    np.testing.assert_allclose(result, 5.0, atol=1e-4)


class ConstantShiftTarget:
    def __init__(self, constant):
        self.constant = constant

    def log_target(self, x):
        return jnp.full((x.shape[0],), self.constant)

    def der_log_target_proposal(self, x, tempering):
        return jnp.zeros_like(x)


@pytest.mark.parametrize("constant", [-2.0, 2.0])
@pytest.mark.parametrize("n", [1, 4])
def test_constant_shift_log_normalizer(
    constant, n, monkeypatch
):
    monkeypatch.setattr(
        "rmc.modules.lfis.NN_LiouvilleFlow",
        lambda config: ZeroFlow(),
    )

    monkeypatch.setattr(
        "rmc.modules.lfis.load_model",
        lambda model, root, name: model,
    )

    fake = make_lfis_fake(ConstantShiftTarget(constant))

    path, logw, logz = LiouvilleFlow.sample(
        fake,
        n,
        True,
        jax.random.key(42),
    )

    np.testing.assert_allclose(logz, constant, atol=1e-6)
    np.testing.assert_allclose(logw, 0.0, atol=1e-6)
    np.testing.assert_allclose(path[-1], path[0])
