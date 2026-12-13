# -*- coding: utf-8 -*-

"""Definitions for sampler modules."""

from functools import partial
from typing import Any, Tuple

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from rmc.utils.config_dict import ConfigDict
from rmc.utils.density import (
    BaseLogDensity,
    GeometricDensityPath,
    LogDensityPath,
    LogDensityPosterior,
)
from rmc.utils.packed_distributions import BasePackedDistribution

RealArray = ArrayLike


class Sampler:
    """Base sampler class.

    This class is the base class for classical sampling methods.
    Each instance supports a single invocation of sample().
    """

    def __init__(
        self,
        config: ConfigDict,
    ):
        """
        Args:
            maxiter: Maximum number of iteration in sampling algorithm.
        """
        self.config = config
        self.itnum = 0
        self._sampling_started = False
        self.maxiter = config["maxiter"]

        # Configure initial sampler
        if isinstance(config["density_cl"], LogDensityPath):  # Path == type 1
            # Use initial density to configure initial sampler
            self.initial_sampler = config["density_cl"].initial.rvs
        elif isinstance(config["density_cl"], LogDensityPosterior):  # Posterior == type 2
            # Use prior density to configure initial sampler
            self.initial_sampler = config["density_cl"].prior.rvs
        else:
            # No initial/prior distribution available from density class
            # use configured sampler class
            if isinstance(config["initial_sampler_cl"], BasePackedDistribution):
                # Packed distribution class: use rvs interface
                self.initial_sampler = config["initial_sampler_cl"].rvs
            else:
                # Jax random function: call directly
                self.initial_sampler = config["initial_sampler_cl"]

        # Check that is possible to sample from configured initial distribution
        if isinstance(self.initial_sampler, BasePackedDistribution):
            assert self.initial_sampler.can_sample

        # Tempering function
        if "tempering_fn" in self.config.keys():
            self.tempering_fn = self.config["tempering_fn"]
            self.tempering = self.tempering_fn(0)
        else:
            self.tempering_fn = None
            self.tempering = None

    def draw_initial_sample(self, key: ArrayLike):
        """Perform the initial sampling."""
        key, subkey = jax.random.split(key)
        return self.initial_sampler(subkey, shape=(self.config["sample_shape"][0],))

    def post_initialization(self, key: ArrayLike, samples: ArrayLike) -> ArrayLike:
        """Perform required random state initialization."""

    def step(self, key: ArrayLike, prev_samples: ArrayLike) -> Tuple[ArrayLike, ArrayLike]:
        """Perform a single sampler step."""

    def sample(self):
        """Initialize and run a single sampling run.

        Create a new sampler instance for each additional run.
        An unsuccessful run also consumes the instance.
        """
        if self._sampling_started:
            raise RuntimeError(
                "Sampler instances are single-use. "
                "Create a new instance for another sampling run."
            )

        self._sampling_started = True

        key = jax.random.PRNGKey(self.config["seed"])
        key, subkey = jax.random.split(key)
        samples = self.draw_initial_sample(subkey)
        key = self.post_initialization(key, samples)

        for self.itnum in range(self.itnum, self.itnum + self.maxiter):
            if self.tempering_fn is not None:
                self.tempering = self.tempering_fn(self.itnum)

            key, samples = self.step(key, samples)
            if self.itnum % self.config["log_freq"] == 0:
                self.print_stats()
        self.print_stats()
        return samples


@jax.jit
def accept_Metropolis(key: ArrayLike, E_old, E_new):
    """Apply Metropolis acceptance criterion.

    (Use exponential form.)

    Args:
        key: Key for random generation.
        deltaE: Change in energy (Enew - Eold).

    Returns:
        `True` if the change in energy is negative (i.e. energy
        decreases) or if the random generation makes the increment in
        energy acceptable. Otherwise, `False` is returned.
    """
    prob = jax.random.uniform(key, shape=(E_old.shape[0],))
    acc = prob < jnp.exp(E_old - E_new)
    acc = acc.reshape((-1, 1)).astype("float32")
    return acc

@jax.jit(static_argnums=(2,))
def compute_energy_pure(q: ArrayLike, p_rn: ArrayLike, D_cl: Any, tempering: float) -> ArrayLike:
    """Compute energy of system.

    The energy of the system is the sum of potential and kinetic
    energy. The potential energy is the logarithm of the unormalized
    posterior. The kinetic energy is half the sum of the square of
    the momentum of the system. This is a pure function - all state 
    passed as arguments.
    
    Args:
        q: System state.
        p_rn: System momentum.
        D_cl: Density class.
        tempering: Current tempering value. 
    
    Returns:
        Energy of the current system configuration.
    """
    potentialE = -D_cl.log_target_proposal(q, tempering)
    kineticE = jnp.sum(p_rn**2, axis=1) / 2.0
    return potentialE + kineticE

### Mass matrix for HMC
class HMC(Sampler):
    """Hamiltonian Monte Carlo (HMC) sampler."""

    def __init__(self, config: ConfigDict):
        """Initialization of HMC class.
        Args:
            config: Dictionary with sampler configuration parameters.
        """
        super().__init__(config)
        # State variables
        self.q_ = jnp.zeros(self.config["sample_shape"])
        # Momentum variables (renormalized such that no separate mass is used)
        self.p_rn_ = jnp.zeros(self.config["sample_shape"])
        # State derivative
        self.q_der_ = jnp.zeros(self.config["sample_shape"])
        # Size of the step for updating the Hamiltonian dynamics
        if "step_size" in self.config.keys():  # Fix value given
            self.step_size_ = self.config["step_size"] * jnp.ones(self.config["sample_shape"])
            self.fix_step_size = True
        else:  # Random (bounded) value (independent for each component)
            self.fix_step_size = False
            self.step_size_ = jnp.zeros(self.config["sample_shape"])

        # Density function
        self.D_cl = self.config["density_cl"]

        # Initialization
        # Number of current acceptances
        self.acceptances = 0
        self.mean_acc = 0
        # Flag to avoid extra computation of derivative
        # (true just in first dynamic step for first iter)
        self.first_derivative = True
        self._gradient_tempering = None
        self.evaluation_counts = {"density": 0, "gradient": 0}

        # Store samples
        self.qall = []
        self.qpath = []
        if "store_path" in self.config.keys():
            self.store_path = self.config["store_path"]
        else:
            self.store_path = False

    def post_initialization(self, key: ArrayLike, samples: ArrayLike) -> ArrayLike:
        """Perform random initialization of required state variables."""
        # Initialize state
        self.q_ = samples.copy()
        self.first_derivative = True
        # Initialize step size randomly (if requested)
        if not self.fix_step_size:
            # Randomly initialize step size for updating Hamiltonian dynamics
            key, subkey = jax.random.split(key)
            self.step_size_ = self.update_stepsize(subkey)
        return key

    def update_stepsize(
        self, key: ArrayLike, min_step_size: float = 1e-4, delta_step_size: float = 5e-3
    ):
        """Update size of the step.

        This is the step for advancing the Hamiltonian dynamics and is
        independent for each component in the state.

        Args:
            key: Key for jax random generation.
            min_step_size: Minimum step size to allow.
            delta_step_size: Maximum increment to allow for the step size.

        Returns:
            A randomly generated step size for each component of the
            state that is between (min_step_size,
            min_step_size + delta_step_size).
        """
        step_size = (
            min_step_size
            + jax.random.uniform(key, shape=self.config["sample_shape"]) * delta_step_size
        )
        return step_size

    def step(self, key: ArrayLike, prev_samples: ArrayLike) -> Tuple[ArrayLike, ArrayLike]:
        """Compute one step of sampler."""
        numleapfrog = self.config["numleapfrog"]
        key, subkey1, subkey2, subkey3 = jax.random.split(key, 4)
        # Initialize momentum variables randomly
        self.p_rn_ = jax.random.normal(subkey1, shape=self.q_.shape)
        # Store old state
        q_old = self.q_.copy()
        p_rn_old = self.p_rn_.copy()
        self.Eold = self.compute_energy(q_old, p_rn_old)
        # Advance state via leapfrog discretization
        self.compute_leapfrog_step(numleapfrog)
        # Negate momentum variables p
        self.p_rn_ = -self.p_rn_
        # Compute new energy
        self.Enew = self.compute_energy(self.q_, self.p_rn_)
        # Metropolis accept/reject
        accept = accept_Metropolis(subkey2, self.Eold, self.Enew)
        self.q_ = accept * self.q_ + (1 - accept) * q_old
        self.p_rn_ = accept * self.p_rn_ + (1 - accept) * p_rn_old
        self.evaluation_counts["gradient"] += q_old.shape[0]
        self.q_der_ = accept * self.q_der_ + (1 - accept) * (-self.D_cl.der_log_target_proposal(q_old, self.tempering))
        self.acceptances = self.acceptances + accept.sum()
        self.mean_acc = accept.mean()

        if not self.fix_step_size:
            # Update step size for Hamiltonian dynamics
            self.step_size_ = self.update_stepsize(subkey3)

        self.qall.append(self.q_)

        return key, self.q_

    def compute_energy(self, q: ArrayLike, p_rn: ArrayLike) -> ArrayLike:
        """Compute energy of system.

        The energy of the system is the sum of potential and kinetic
        energy. The potential energy is the logarithm of the unormalized
        posterior. The kinetic energy is half the sum of the square of
        the momentum of the system.

        Args:
            q: System state.
            p_rn: System momentum.

        Returns:
            Energy of the current system configuration.
        """
        self.evaluation_counts["density"] += q.shape[0]
        return compute_energy_pure(q, p_rn, self.D_cl, self.tempering)

    def leapfrog_scan_body(self, st: Tuple[ArrayLike], dum: ArrayLike):
        """Innermost update of leapfrog algorithm.

        This function formats the innermost update of the leapfrog
        algorithm to be computed via :meth:`jax.lax.scan`. This is done
        to reduce computation time via the jit functionality of jax.

        Args:
            st: Current state described via the tuple :math:`(q^{(t)}, p^{(t)})`
             with :math:`q` state and :math:`p` momentum variables.
            dum: Dummy variable. `lax.scan` assumes that the function
                to scan has two parameters: a carry of the state and
                an auxiliary input xs. In this case, we only need the
                previous state, so the auxiliary variable is a dummy
                input to satisfy the :meth:`jax.lax.scan` format.

        Returns:
            Updated state via tuple :math:`(q^{(t+1)}, p^{(t+1)})` and
            the current slice :math:`q^{(t+1)}`. The latter is to gather
            and return the complete trajectory (if requested).
        """
        # q-step
        q = st[0] + self.step_size_ * st[1]
        # update der_q_
        q_der = -self.D_cl.der_log_target_proposal(q, self.tempering)
        # Half p-steps merged
        p = st[1] - self.step_size_ * q_der
        return (q, p), q

    def compute_leapfrog_step(self, numsteps: int = 1):
        """Advance state using leapfrog numerical discretization."""
        # Refresh gradients when the cached potential has changed.
        if (
            self.first_derivative
            or self._gradient_tempering != self.tempering
        ):
            self.evaluation_counts["gradient"] += self.q_.shape[0]
            self.q_der_ = -self.D_cl.der_log_target_proposal(
                self.q_, self.tempering
            )  # update der_q
            self.first_derivative = False
            self._gradient_tempering = self.tempering
        
        qpath = []
        if self.store_path:
            qpath.append(self.q_)
        # Initial half p-step
        self.p_rn_ = self.p_rn_ - self.step_size_ * self.q_der_ / 2.0

        # Core repetitions of leapfrog steps implemented via lax.scan
        self.evaluation_counts["gradient"] += (numsteps - 1) * self.q_.shape[0]
        (self.q_, self.p_rn_), qpath_ = jax.lax.scan(
            self.leapfrog_scan_body, (self.q_, self.p_rn_), xs=None, length=numsteps - 1
        )

        if self.store_path:
            qpath.extend(qpath_)

        # last q-step
        self.q_ = self.q_ + self.step_size_ * self.p_rn_
        if self.store_path:
            qpath.append(self.q_)
            self.qpath.append(qpath)

        # Final half p-step
        self.evaluation_counts["gradient"] += self.q_.shape[0]
        self.q_der_ = -self.D_cl.der_log_target_proposal(self.q_, self.tempering)  # update der_q_
        self.p_rn_ = self.p_rn_ - self.step_size_ * self.q_der_ / 2.0

    def print_stats(self):
        """Print statistics computed during sample generation."""
        print(
            f"Iter: {self.itnum:>5d}, acceptances: {self.acceptances:>7.6e}, Eold: {self.Eold[0]:>13.6e}, Enew: {self.Enew[0]:>13.6e}"
        )


class RWMH(Sampler):
    """Gaussian random-walk Metropolis-Hastings sampler."""

    def __init__(self, config: ConfigDict):
        super().__init__(config)

        import math

        if "step_size" not in config:
            raise ValueError("RWMH requires a step_size")

        self.step_size = float(config["step_size"])
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive")

        if self.tempering_fn is not None:
            raise ValueError("RWMH requires a stationary target")

        self.D_cl = self.config["density_cl"]
        self.q_ = jnp.zeros(self.config["sample_shape"])
        self.logp_ = None

        self.acceptances = 0
        self.mean_acc = 0.0
        self.evaluation_counts = {"density": 0, "gradient": 0}
        self.qall = []

    def post_initialization(self, key: ArrayLike, samples: ArrayLike) -> ArrayLike:
        """Initialize states and cached target log densities."""
        self.q_ = jnp.asarray(samples)
        self.logp_ = jnp.reshape(
            self.D_cl.log_target_proposal(self.q_, self.tempering),
            (-1,),
        )

        chains = self.config["sample_shape"][0]
        if self.q_.shape != tuple(self.config["sample_shape"]):
            raise ValueError("Initial samples have an unexpected shape")
        if self.logp_.shape != (chains,):
            raise ValueError("Target log density must return one value per chain")

        self.evaluation_counts["density"] += chains
        return key

    def step(self, key: ArrayLike, prev_samples: ArrayLike) -> Tuple[ArrayLike, ArrayLike]:
        """Perform one independent Metropolis transition per chain."""
        key, noise_key, accept_key = jax.random.split(key, 3)

        proposal = self.q_ + self.step_size * jax.random.normal(noise_key, shape=self.q_.shape)

        proposal_logp = jnp.reshape(
            self.D_cl.log_target_proposal(proposal, self.tempering),
            (-1,),
        )

        chains = self.q_.shape[0]
        self.evaluation_counts["density"] += chains

        log_uniform = jnp.log(jax.random.uniform(accept_key, shape=(chains,)))
        accept = log_uniform < jnp.minimum(0.0, proposal_logp - self.logp_)

        self.q_ = jnp.where(accept[:, None], proposal, self.q_)
        self.logp_ = jnp.where(accept, proposal_logp, self.logp_)

        self.acceptances += jnp.sum(accept)
        self.mean_acc = jnp.mean(accept.astype(jnp.float32))
        self.qall.append(self.q_)

        return key, self.q_

    def print_stats(self):
        """Report cumulative proposal acceptance."""
        proposals = (self.itnum + 1) * self.q_.shape[0]
        acceptance_rate = self.acceptances / proposals
        print(f"Iter: {self.itnum:>5d}, " f"acceptance_rate: {float(acceptance_rate):>11.6f}")


class SMC(Sampler):
    """Sequential Monte Carlo sampler."""

    def __init__(self, Nsamples: int, T: int, config: ConfigDict):
        """
        Args:
            Nsamples: Number of samples to draw.
            T: Number of tempering scales.
            config: Dictionary with sampler configuration parameters.
        """
        density = config['density_cl']
        if isinstance(density, BaseLogDensity) and not isinstance(
            density, (LogDensityPath, LogDensityPosterior)
        ):
            initial = config.get('initial_sampler_cl')
            if not isinstance(initial, BasePackedDistribution):
                raise ValueError(
                    'Ordinary-density SMC requires a normalized '
                    'reference distribution with rvs and log_pdf.'
                )
            config = config.copy()
            config['density_cl'] = GeometricDensityPath(density, initial)

        self.Nsamples = Nsamples
        super().__init__(config)
        self.numsteps = self.config["numsteps"]
        # Unnormalized log-weights
        self.logw = jnp.log(jnp.ones(self.Nsamples) / self.Nsamples)
        # log of normalization constant
        self.logZ = 0.0
        self.weight_density_evaluations = 0

        # HMC Object -> sampler state is HMC state
        self.hmc_ = HMC(config)

        # Density function
        self.D_cl = self.config["density_cl"]
        # Effective sample size threshold for resampling
        self.ESS_threshold = self.config["ESS_thres"]
        self.ess = 1.0

    @property
    def log_z_estimate(self):
        """Estimate log(Z_t / Z_0) at the current tempering stage.

        Includes accumulated resampling contributions and the current
        unresampled particle weights. This is an absolute log-normalizer
        estimate when the initial unnormalized density has Z_0 = 1.
        """
        return self.logZ + jax.scipy.special.logsumexp(self.logw, axis=-1)

    @property
    def evaluation_counts(self):
        """Total target evaluations, including HMC mutations."""
        return {
            "density": self.weight_density_evaluations + self.hmc_.evaluation_counts["density"],
            "gradient": self.hmc_.evaluation_counts["gradient"],
        }

    def post_initialization(self, key: ArrayLike, samples: ArrayLike) -> ArrayLike:
        """Perform random initialization of required state variables."""
        return self.hmc_.post_initialization(key, samples)

    def step(
        self,
        key: ArrayLike,
        prev_samples: ArrayLike,
    ) -> Tuple[ArrayLike, ArrayLike]:
        """Compute one step of sampler."""
        beta_current = self.tempering_fn(self.itnum)
        beta_next = self.tempering_fn(self.itnum + 1)
        self.weight_density_evaluations += 2 * self.hmc_.q_.shape[0]
        dlogtw = (
            self.D_cl.log_target_proposal(self.hmc_.q_, beta_next)
            - self.D_cl.log_target_proposal(self.hmc_.q_, beta_current)
        ).squeeze()
        self.logw = self.logw + dlogtw

        self.ess = self.compute_ess()
        if self.ess < self.config["ESS_thres"]:
            self.logZ = self.logZ + jax.scipy.special.logsumexp(self.logw, axis=-1)
            key, subkey = jax.random.split(key)
            self.resample(subkey)
            print(f"!Resampled at tStep = {self.itnum:>5d}; logZ = {self.logZ:>15.10f}")

        # Advance sample via HMC
        samples = self.hmc_.q_
        # Mutate at the destination temperature of the weight update.
        self.hmc_.tempering = beta_next
        for i in range(self.numsteps):
            key, samples = self.hmc_.step(key, samples)

        return key, samples

    def compute_ess(self):
        """Compute effective sample size (ESS)."""
        first_term = 2.0 * jax.scipy.special.logsumexp(self.logw, axis=-1)
        second_term = jax.scipy.special.logsumexp(2.0 * self.logw, axis=-1)
        return jnp.exp(first_term - second_term) / self.Nsamples

    def resample(self, key: ArrayLike):
        """Resample particles."""
        index = jax.random.choice(
            key,
            jnp.arange(self.Nsamples),
            shape=(self.Nsamples,),
            replace=True,
            p=jax.nn.softmax(self.logw, axis=-1),
        )
        self.hmc_.q_ = self.hmc_.q_[index, :]
        # Keep cached gradients aligned with their particle ancestors.
        self.hmc_.q_der_ = self.hmc_.q_der_[index, :]
        self.logw = jnp.log(jnp.ones(self.Nsamples) / self.Nsamples)

    def print_stats(self):
        """Print statistics computed during sample generation."""
        logZ = self.logZ + jax.scipy.special.logsumexp(self.logw, axis=-1)
        print(
            f"Iter: {self.itnum:>5d}, fraction_acceptances: {self.hmc_.mean_acc:>11.10f}, ESS: {self.ess:>12.10f}, logZ: {logZ:>15.10f}"
        )
