# -*- coding: utf-8 -*-

"""Definitions for sampler modules based on Stein variational gradient descent."""

from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from rmc.modules.sampler import Sampler
from rmc.utils.config_dict import ConfigDict
from rmc.utils.kernels import RBF_Gramm

RealArray = ArrayLike

@jax.jit
def svgd_kernel_pure(particles: ArrayLike, kpar: float, kpar0: float = -1.0) -> Tuple[ArrayLike, ArrayLike, float]:
    """Compute Kernel matrix and corresponding derivative.

    Args:
        particles: Samples to evaluate kernel matrix and derivatives.
        kpar: Kernel parameter.
        kpar0: Flag to indicate whether to adapt the kernel parameter.

    Returns:
        A m_x by m_x matrix of kernel evaluation between all pairs that can be
        obtained from the samples and a m_x by m_x matrix corresponding to the
        derivative with respect to the sample positions (x).
    """
    
    # If an initial parameter was not specified, i.e. kpar0 < 0
    # Then: periodically adapt the kernel parameter
    # Otherwise: do not adapt the kernel parameter
    Kxy, kpar = jax.lax.cond(kpar0 < 0, lambda x, y: RBF_Gramm(x), lambda x, y: RBF_Gramm(x, y), *(particles, kpar))

    # Vectorized computation instead of Python loop
    dxkxy = -jnp.matmul(Kxy, particles)
    sumkxy = jnp.sum(Kxy, axis=1, keepdims=True)
    dxkxy = dxkxy + particles * sumkxy
    dxkxy = dxkxy / kpar
    return (Kxy, dxkxy, kpar)


class SVGD(Sampler):
    """Stein Variational Gradient Descent (SVGD) sampler."""

    def __init__(self, Nsamples: int, config: ConfigDict):
        """
        Args:
            Nsamples: Number of samples to draw.
            config: Dictionary with sampler configuration parameters.
        """
        self.Nsamples = Nsamples
        super().__init__(config)
        self.maxiter = self.config["maxiter"]
        self.step_size_ = self.config["step_size"]

        # Density function
        self.D_cl = self.config["density_cl"]

        # Kernel configuraion
        # self.kernel = self.config["kernel"]
        self.kpar = self.config["kernel_parameter"]
        self.kpar0 = self.kpar
        self.alpha = self.config["update_weight"]
        self.historical_grad = jnp.zeros(self.config["sample_shape"])
        self.evaluation_counts = {"density": 0, "gradient": 0}

    def post_initialization(self, key: ArrayLike, samples: ArrayLike) -> ArrayLike:
        """Perform required random state initialization."""
        self.theta = samples.copy()
        return key

    def step(
        self,
        key: ArrayLike,
        prev_samples: ArrayLike,
    ) -> Tuple[ArrayLike, ArrayLike]:
        """Compute one step of sampler."""
        # lnpgrad = lnprob(prev_samples)
        self.evaluation_counts["gradient"] += prev_samples.shape[0]
        lnpgrad = self.D_cl.der_log_target_proposal(prev_samples)
        # calculate kernel matrix and derivative
        kxy, dxkxy, self.kpar = svgd_kernel_pure(prev_samples, self.kpar, self.kpar0)
        gradx = (jnp.matmul(kxy, lnpgrad) + dxkxy) / prev_samples.shape[0]

        # adagrad with momentum
        fudge_factor = 1e-6
        if self.itnum == 0:
            self.historical_grad = gradx**2
        else:
            self.historical_grad = self.alpha * self.historical_grad + (1 - self.alpha) * gradx**2

        adj_grad = jnp.divide(gradx, fudge_factor + jnp.sqrt(self.historical_grad))
        samples = prev_samples + self.step_size_ * adj_grad

        return key, samples

    def print_stats(self):
        """Print statistics computed during sample generation."""
        print(f"Iter: {self.itnum:>5d}, RBF variance: {self.kpar:>7.6e}")
