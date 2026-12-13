# -*- coding: utf-8 -*-

"""Definitions of density functions to sample from."""

from abc import ABC, abstractmethod
from functools import partial
from typing import Optional

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from rmc.utils.packed_distributions import (
    PackedMultivariateNormal,
)

RealArray = ArrayLike


class BaseLogDensity(ABC):
    """Base density class for sampling from unnormalized density functions.

    A :class:`BaseLogDensity` is the base class for constructing density functions
    to sample from.
    """

    @abstractmethod
    def __init__(self, **kwargs):
        """Initialize variables and supplementary functions for density
        evaluation (e.g. tempering).

        Args:
            kwargs: Additional arguments that may be used by derivated classes.
        """
        raise NotImplementedError

    @abstractmethod
    def log_target(self, x: RealArray) -> RealArray:
        r"""Definition of log-target density function, i.e. the unnormalized
        probability density function that is hard-to-sample.

        The unnormalized target density function is denoted as :math:`\tilde{\nu}(x)`.

        Args:
            x: Array of samples to evaluate log-target density.

        Returns:
            Array of evaluated log-target density.
        """
        raise NotImplementedError

    @partial(jax.jit, static_argnums=(0,))
    def log_target_proposal(self, x: RealArray, tempering: Optional[RealArray] = None) -> RealArray:
        """Definition of the logarithm of the target proposal density function to
        use in the sampling method.

        The target proposal may correspond to a tempered density, a time dependent
        target density (usually denoted as type 1 density in the literature
        :cite:`tian-2024-lfis`) or a posterior density in Bayesian sampling (usually
        denoted as type 2 density in the literature :cite:`tian-2024-lfis`).

        Args:
            x: Array of samples to evaluate target proposal.
            tempering: Tempering factor (if used).

        Returns:
            Array of evaluated log of the target proposal.
        """
        if tempering is None:
            return self.log_target(x)
        else:  # Evaluate using tempering function
            return tempering * self.log_target(x)

    def der_log_target_proposal(
        self, x: RealArray, tempering: Optional[RealArray] = None
    ) -> RealArray:
        """Definition of the derivative of the logarithm of the target proposal
        density function to use in the sampling method.

        Args:
            x: Array of samples to evaluate derivative of log-target proposal.
            tempering: Tempering factor (if used).

        Returns:
            Array of evaluated derivative of log-target proposal.
        """
        der_logtarget = jax.vmap(jax.grad(self.log_target))
        if tempering is None:
            return der_logtarget(x)
        else:
            return tempering * der_logtarget(x)


class LogDensityPath(BaseLogDensity):
    r"""Abstract class defining methods for sampling from type 1 unnormalized
    density functions.

    The type 1 density function :cite:`tian-2024-lfis` is a time dependent
    target density function :math:`\tilde{\rho}_{*}(x, t)` representing the
    gradual deformation of an easy-to-sample initial density function :math:`\mu`
    into a target hard-to-sample density function :math:`\nu`. This is defined as

    .. math:: \tilde{\rho}_{*}(x, t) = \mu^{1 - \tau(t)}(x) \; \tilde{\nu}^{\tau(t)}(x) \;,

    with :math:`\tau(t)` a schedule function monotonically transforming time
    :math:`t`.

    Must use an initial distribution :math:`\mu` that has log pdf and can
    generate samples.
    """

    @abstractmethod
    def __init__(self, **kwargs):
        """Initialize variables and supplementary functions for density
        evaluation (e.g. tempering).

        An initial distribution that has log pdf and can generate samples
        must be defined.

        Args:
            kwargs: Additional arguments that may be used by derivated classes.
        """
        raise NotImplementedError

    @abstractmethod
    def log_initial(self, x: RealArray) -> RealArray:
        r"""Definition of log-initial density function.

        This is an an easy-to-sample initial density function denoted as
        :math:`\mu(x)`.

        Args:
            x: Array of samples to evaluate log-initial density.

        Returns:
            Array of evaluated log-base density.
        """
        raise NotImplementedError

    def log_target_proposal(self, x: RealArray, tempering: Optional[RealArray] = None) -> RealArray:
        r"""Definition of the logarithm of the type 1 target proposal density
        function to use in the sampling method.

        The target proposal corresponds to :math:`\tilde{\rho}_{*}(x, t)`.

        Args:
            x: Array of samples to evaluate target proposal.
            tempering: Tempering factor along the geometric path. None selects the terminal target.

        Returns:
            Array of evaluated type 1 log-target density proposal function.
        """
        if tempering is None:
            return self.log_target(x)
        else:  # Evaluate using tempering function
            return (1.0 - tempering) * self.log_initial(x) + tempering * self.log_target(x)

    def der_log_target_proposal(
        self, x: RealArray, tempering: Optional[RealArray] = None
    ) -> RealArray:
        """Definition of the derivative of the logarithm of the type 1 target
        proposal density function to use in the sampling method.

        Args:
            x: Array of samples to evaluate derivative of log-target proposal.
            tempering: Tempering factor along the geometric path. None selects the terminal target.

        Returns:
            Array of evaluated derivative of type 1 log-target proposal function.
        """
        der_loginitial = jax.vmap(jax.grad(self.log_initial))
        der_logtarget = jax.vmap(jax.grad(self.log_target))
        if tempering is None:
            return der_logtarget(x)
        else:
            return (1.0 - tempering) * der_loginitial(x) + tempering * der_logtarget(x)


class GeometricDensityPath(LogDensityPath):
    """Geometric path from a normalized reference to a target.

    The reference must provide sampling and a differentiable
    joint log-density with support suitable for the target.
    """

    def __init__(self, target, initial):
        self.target = target
        self.initial = initial

    def log_initial(self, x):
        return self.initial.log_pdf(x).squeeze()

    def log_target(self, x):
        return self.target.log_target(x)

    def der_log_target_proposal(self, x, tempering=None):
        target_score = self.target.der_log_target_proposal(x, None)

        if tempering is None:
            return target_score

        initial_score = jax.vmap(jax.grad(self.log_initial))(x)

        return (
            (1.0 - tempering) * initial_score
            + tempering * target_score
        )


class LogDensityPosterior(BaseLogDensity):
    r"""Abstract class defining methods for sampling from type 2 unnormalized
    density functions.

    The type 2 density function :cite:`tian-2024-lfis` is a time dependent
    target density function :math:`\tilde{\rho}_{*}(x, t)` representing the
    posterior density in Bayesian sampling where a prior density function
    :math:`\pi` and a likelihood density function :math:`L` are given. This
    is defined as

    .. math:: \tilde{\rho}_{*}(x, t) = L^{\tau(t)}(x) \; \pi(x)  \;,

    with :math:`\tau(t)` a schedule function monotonically transforming time
    :math:`t`.

    Must use a prior distribution :math:`\pi` that has log pdf and can
    generate samples.
    """

    @abstractmethod
    def __init__(self, **kwargs):
        """Initialize variables and supplementary functions for density
        evaluation (e.g. tempering).

        A prior distribution that has log pdf and can generate samples
        must be defined.

        Args:
            kwargs: Additional arguments that may be used by derivated classes.
        """
        raise NotImplementedError

    @abstractmethod
    def log_prior(self, x: RealArray) -> RealArray:
        """Definition of log-prior density function.

        The prior corresponds to :math:`\pi(x)`.

        Args:
            x: Array of samples to evaluate log-prior.

        Returns:
            Array of evaluated log-prior.
        """
        raise NotImplementedError

    @abstractmethod
    def log_likelihood(self, x: RealArray) -> RealArray:
        """Definition of log-likelihood density function.

        The likelihood corresponds to :math:`L(x)`.

        Args:
            x: Array of samples to evaluate log-likelihood.

        Returns:
            Array of evaluated log-likelihood.
        """
        raise NotImplementedError

    def log_target(self, x: RealArray) -> RealArray:
        """Definition of log-target density function.

        The terminal target is the unnormalized posterior,
        including both the prior and likelihood.
        """
        return self.log_likelihood(x) + self.log_prior(x)

    def log_target_proposal(self, x: RealArray, tempering: Optional[RealArray] = None) -> RealArray:
        r"""Definition of the logarithm of the type 2 target proposal density
        function to use in the sampling method.

        The target proposal corresponds to :math:`\tilde{\rho}_{*}(x, t)`.

        Args:
            x: Array of samples to evaluate target proposal.
            tempering: Tempering factor (if used).

        Returns:
            Array of evaluated type 2 log-target density proposal function.
        """
        if tempering is None:
            return self.log_likelihood(x) + self.log_prior(x)
        else:  # Evaluate using tempering function
            return tempering * self.log_likelihood(x) + self.log_prior(x)

    def der_log_target_proposal(
        self, x: RealArray, tempering: Optional[RealArray] = None
    ) -> RealArray:
        """Definition of the derivative of the logarithm of the type 2 target
        proposal density function to use in the sampling method.

        Args:
            x: Array of samples to evaluate derivative of log-target proposal.
            tempering: Tempering factor (if used).

        Returns:
            Array of evaluated derivative of type 2 log-target proposal function.
        """
        der_logprior = jax.vmap(jax.grad(self.log_prior))
        der_loglk = jax.vmap(jax.grad(self.log_likelihood))
        if tempering is None:
            return der_loglk(x) + der_logprior(x)
        else:
            return tempering * der_loglk(x) + der_logprior(x)


class LinearRegressionDensity(LogDensityPosterior):
    """Class to evaluate logs for a linear regression
    model with fixed noise standard deviation."""

    def __init__(
        self,
        dim: int,
        data_x: ArrayLike,
        data_y: ArrayLike,
        stddev: float,
        mean_prior: ArrayLike,
        stddev_prior: ArrayLike,
    ):
        """Initialize variables and supplementary functions for energy
        evaluation.

        Args:
            dim: Dimension of regression problem.
            data_x: Array with feature (input) data.
            data_y: Array with linear model response (output) data.
            stddev: Noise standard deviation.
            mean_prior: Array with mean of the prior for the linear regression.
            stddev_prior: Array with standard deviation of the prior for the linear regression.
        """
        # Store problem definition
        self.dim = dim
        self.data_x = jnp.array(data_x)
        self.data_y = jnp.array(data_y)
        self.stddev = stddev
        self.var = stddev**2
        self.D = self.data_x.shape[0]  # Size of provided data
        # Create and store prior distribution
        mean_prior = jnp.array(mean_prior)
        cov_prior = jnp.diagflat(jnp.array(stddev_prior) ** 2)
        self.prior = PackedMultivariateNormal(mean_prior, cov_prior)

    def log_prior(self, x: RealArray) -> RealArray:
        """Definition of log-prior density function.

        The prior corresponds to :math:`\pi(x)`.

        Args:
            x: Array of samples to evaluate log-prior.

        Returns:
            Array of evaluated log-prior.
        """
        return self.prior.log_pdf(x).squeeze()

    @partial(jax.jit, static_argnums=(0,))
    def log_likelihood(self, x: RealArray) -> RealArray:
        """Definition of log-likelihood function for linear
        regression model with fixed noise standard deviation.

        This corresponds to a multi-variate normal distribution
        with the same constant noise standard deviation in all
        the problem dimensions.

        Note: This method is JIT-compiled. It accesses data attributes
        (self.data_x, self.data_y, self.var) set during __init__.
        Do not modify these attributes after initialization.

        Args:
            x: Array of samples to evaluate log-likelihood.
        Returns:
            Array of evaluated log-likelihood.
        """
        y_eval = jnp.sum(x.reshape((-1, 1, x.shape[-1])) * self.data_x, axis=-1)
        ll = (
            -0.5 * jnp.sum((self.data_y - y_eval) ** 2 / self.var, axis=-1)
            - 0.5 * self.D * jnp.log(2 * jnp.pi)
            - 0.5 * self.D * jnp.log(self.var)
        )
        ll = ll.squeeze()

        return ll
