import jax
import jax.numpy as jnp

import pytest

from rmc.modules.sampler import HMC, SMC
from rmc.utils.packed_distributions import PackedMultivariateNormal


class GaussianTarget:
    """Gaussian target with a reproducible random SPD covariance."""

    def __init__(self):
        key = jax.random.key(1234)
        B = jax.random.normal(key, shape=(2, 2))
        covariance = B @ B.T + 0.5 * jnp.eye(2)
        self.precision = jnp.linalg.inv(covariance)

    def log_target_proposal(self, q, tempering=None):
        return -0.5 * jnp.einsum("ni,ij,nj->n", q, self.precision, q)

    def der_log_target_proposal(self, q, tempering=None):
        return -(q @ self.precision)


class SetupTest:
    def __init__(self):
        self.key = jax.random.key(4444)

        self.N = 20  # Number of particles
        self.d = 2  # dimension
        prior_mean = 0.0
        prior_std = 1.0

        self.T = 32
        sched = jnp.linspace(0, 1, self.T + 1)
        tempering_fn = lambda tstep: sched[tstep]

        density = GaussianTarget()

        prior_mean_arr = prior_mean * jnp.ones((1, self.d))
        prior_covariance_arr = jnp.diagflat((prior_std * jnp.ones((self.d,))) ** 2).reshape(
            (1, self.d, self.d)
        )

        sampler0 = PackedMultivariateNormal(prior_mean_arr, prior_covariance_arr)

        self.smp_conf = {
            "seed": 0,
            "sample_shape": (self.N, self.d),
            "initial_sampler_cl": sampler0,
            "maxiter": 1,
            "numsteps": 10,
            "numleapfrog": 20,
            "log_freq": 2,
            "density_cl": density,
            "ESS_thres": 0.98,
            "step_size": 0.01,
            "tempering_fn": tempering_fn,
        }


@pytest.fixture(scope="module")
def testobj():
    yield SetupTest()


def test_create_HMC(testobj):
    try:
        HMCobj = HMC(testobj.smp_conf)
    except Exception as e:
        print(e)
        assert 0


def test_run_HMC(testobj):
    config = dict(testobj.smp_conf)
    config["sample_shape"] = (1, testobj.d)
    HMCobj = HMC(config)
    try:
        HMCobj.sample()
    except Exception as e:
        print(e)
        assert 0


def test_create_SMC(testobj):
    try:
        SMCobj = SMC(testobj.N, testobj.T, testobj.smp_conf)
    except Exception as e:
        print(e)
        assert 0


def test_run_SMC(testobj):
    SMCobj = SMC(testobj.N, testobj.T, testobj.smp_conf)
    try:
        SMCobj.sample()
    except Exception as e:
        print(e)
        assert 0
