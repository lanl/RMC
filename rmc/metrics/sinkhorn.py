# -*- coding: utf-8 -*-

"""Entropic optimal transport and debiased Sinkhorn divergence."""

from numbers import Integral, Real

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp
from jax.typing import ArrayLike

from rmc.utils.kernels import cdistSQ


class SinkhornNumericalError(RuntimeError):
    """Numerical failure during Sinkhorn evaluation."""


def _enable_x64():
    """Return a local JAX double-precision context."""
    context = getattr(jax, "enable_x64", None)

    if context is None:
        context = getattr(
            jax.experimental, "enable_x64", None
        )

    if context is None:
        raise RuntimeError(
            "A local JAX float64 context is unavailable."
        )

    return context()


@jax.jit
def _sinkhorn_iterations(cost, epsilon, log_v, budget):
    """Advance ordinary log-domain Sinkhorn iterations."""
    n, m = cost.shape

    log_a = -jnp.log(
        jnp.asarray(n, dtype=cost.dtype)
    )
    log_b = -jnp.log(
        jnp.asarray(m, dtype=cost.dtype)
    )

    log_k = -cost / epsilon

    def update(_, state):
        _, v = state

        u = log_a - logsumexp(
            log_k + v[None, :], axis=1
        )

        v = log_b - logsumexp(
            log_k + u[:, None], axis=0
        )

        return u, v

    initial = (
        jnp.zeros(n, dtype=cost.dtype),
        log_v,
    )

    return jax.lax.fori_loop(
        0, budget, update, initial
    )


def _relative_marginal_residual(p, a, b):
    """Maximum relative violation of either marginal."""
    return float(max(
        np.max(np.abs(p.sum(axis=1) - a) / a),
        np.max(np.abs(p.sum(axis=0) - b) / b),
    ))


def _round_transport_coupling(p, a, b):
    """Construct a feasible coupling by marginal rounding."""
    q = p.copy()

    row_mass = q.sum(axis=1)
    row_scale = np.ones_like(a)

    np.divide(
        a,
        row_mass,
        out=row_scale,
        where=row_mass > 0,
    )

    q *= np.minimum(row_scale, 1.0)[:, None]

    col_mass = q.sum(axis=0)
    col_scale = np.ones_like(b)

    np.divide(
        b,
        col_mass,
        out=col_scale,
        where=col_mass > 0,
    )

    q *= np.minimum(col_scale, 1.0)[None, :]

    ea = np.maximum(a - q.sum(axis=1), 0.0)
    eb = np.maximum(b - q.sum(axis=0), 0.0)

    mass = float(ea.sum())

    if mass > 0:
        q += np.outer(ea, eb) / mass

    if not np.all(np.isfinite(q)) or np.any(q < 0):
        raise SinkhornNumericalError(
            "Invalid rounded Sinkhorn coupling."
        )

    residual = _relative_marginal_residual(q, a, b)

    if not np.isfinite(residual) or residual > 1e-10:
        raise SinkhornNumericalError(
            "Sinkhorn marginal rounding failed."
        )

    return q


def _transport_bounds(cost, epsilon, log_u, log_v):
    """Compute numerical primal and dual bounds at fixed epsilon."""
    cost = np.asarray(cost, dtype=np.float64)
    u = np.asarray(log_u, dtype=np.float64)
    v = np.asarray(log_v, dtype=np.float64)

    if not (
        np.all(np.isfinite(cost))
        and np.all(np.isfinite(u))
        and np.all(np.isfinite(v))
    ):
        raise SinkhornNumericalError(
            "Nonfinite Sinkhorn numerical state."
        )

    n, m = cost.shape

    a = np.full(n, 1.0 / n)
    b = np.full(m, 1.0 / m)

    log_a = -np.log(float(n))
    log_b = -np.log(float(m))

    with np.errstate(over="ignore", invalid="ignore"):
        log_p = (
            u[:, None]
            - cost / epsilon
            + v[None, :]
        )

        p = np.exp(log_p)

    if not np.all(np.isfinite(p)):
        raise SinkhornNumericalError(
            "Nonfinite Sinkhorn coupling."
        )

    residual = _relative_marginal_residual(p, a, b)

    q = _round_transport_coupling(p, a, b)

    # Evaluate q log(q) only on positive entries.
    positive = q > 0
    values = q[positive]

    entropy = (
        np.sum(values * np.log(values))
        - (log_a + log_b) * q.sum()
    )

    upper = float(
        np.sum(q * cost) + epsilon * entropy
    )

    # Convert logarithmic scaling variables to dual potentials
    # for KL regularization relative to the product marginals.
    f = epsilon * (u - log_a)
    g = epsilon * (v - log_b)

    lower = float(
        np.dot(a, f)
        + np.dot(b, g)
        - epsilon * (p.sum() - 1.0)
    )

    if not all(np.isfinite(
        [lower, upper, residual]
    )):
        raise SinkhornNumericalError(
            "Nonfinite Sinkhorn objective bounds."
        )

    # Allow for floating-point cancellation. This is numerical
    # padding, not a formally verified roundoff bound.
    scale = max(
        1.0,
        abs(lower),
        abs(upper),
        float(np.max(cost)),
        epsilon,
    )

    slack = 1e-12 * scale

    if lower > upper + slack:
        raise SinkhornNumericalError(
            "Inconsistent Sinkhorn objective bounds."
        )

    return (
        lower - slack,
        upper + slack,
        residual,
    )


class _TransportState:
    """Internal state of a single regularized transport solve."""

    def __init__(
        self, cost, epsilon, max_iterations
    ):
        self.cost = cost
        self.epsilon = epsilon
        self.max_iterations = max_iterations

        self.iterations = 0
        self.lower = -np.inf
        self.upper = np.inf
        self.residual = np.inf

        self.log_u = None
        self.log_v = jnp.zeros(
            cost.shape[1], dtype=cost.dtype
        )

    @property
    def remaining(self):
        return self.max_iterations - self.iterations

    @property
    def gap(self):
        return self.upper - self.lower

    def _advance(self, epsilon, count):
        if count < 1 or count > self.remaining:
            raise RuntimeError(
                "Invalid Sinkhorn iteration budget."
            )

        self.log_u, self.log_v = _sinkhorn_iterations(
            self.cost,
            epsilon,
            self.log_v,
            count,
        )

        self.iterations += count

        if not (
            bool(jnp.all(jnp.isfinite(self.log_u)))
            and bool(jnp.all(jnp.isfinite(self.log_v)))
        ):
            raise SinkhornNumericalError(
                "Nonfinite Sinkhorn dual potentials."
            )

    def initialize(self, check_interval):
        """Warm-start the requested final regularization."""
        maximum = float(jnp.max(self.cost))

        if not np.isfinite(maximum):
            raise SinkhornNumericalError(
                "Nonfinite Sinkhorn cost matrix."
            )

        schedule = [max(maximum, self.epsilon)]

        while schedule[-1] > self.epsilon:
            schedule.append(max(
                0.25 * schedule[-1],
                self.epsilon,
            ))

        # Reserve at least one iteration at the final epsilon.
        previous = None

        for epsilon in schedule[:-1]:
            count = min(25, self.remaining - 1)

            if count <= 0:
                break

            if previous is not None:
                self.log_v = (
                    previous / epsilon
                ) * self.log_v

            self._advance(epsilon, count)
            previous = epsilon

        if previous is not None:
            self.log_v = (
                previous / self.epsilon
            ) * self.log_v

        self.refine(check_interval)

    def refine(self, check_interval):
        """Advance the final problem and retain the best bounds."""
        count = min(check_interval, self.remaining)

        self._advance(self.epsilon, count)

        lower, upper, residual = _transport_bounds(
            self.cost,
            self.epsilon,
            self.log_u,
            self.log_v,
        )

        best_lower = max(self.lower, lower)
        best_upper = min(self.upper, upper)

        if best_lower > best_upper:
            raise SinkhornNumericalError(
                "Inconsistent accumulated Sinkhorn bounds."
            )

        self.lower = best_lower
        self.upper = best_upper
        self.residual = residual


def sinkhorn_divergence(
    samples: ArrayLike,
    reference_samples: ArrayLike,
    epsilon: float = 0.1,
    *,
    objective_atol: float = 1e-4,
    objective_rtol: float = 1e-2,
    max_iterations: int = 5000,
    check_interval: int = 250,
) -> float:
    """Compute Sinkhorn divergence with objective accuracy control.

    The empirical measures have uniform weights and matching shapes.
    The ground cost is squared Euclidean distance, and entropic OT
    uses KL regularization relative to the product marginals.

    The returned value is the midpoint of numerical primal-dual
    bounds on the divergence. Convergence requires the interval
    half-width to be at most objective_atol plus objective_rtol
    times the absolute midpoint.

    objective_atol has squared-distance units. objective_rtol is
    dimensionless. The iteration budget applies separately to each
    of the three transport problems and includes continuation.

    Failure to achieve the requested accuracy within the iteration
    budget raises SinkhornNumericalError.

    Invalid inputs raise ValueError. Numerical failures raise
    SinkhornNumericalError. This function is not directly JIT-compatible.
    """
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, Real)
        or not np.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError(
            "epsilon must be finite and positive."
        )

    for name, value in (
        ("objective_atol", objective_atol),
        ("objective_rtol", objective_rtol),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                f"{name} must be finite and nonnegative."
            )

    if objective_atol == 0 and objective_rtol == 0:
        raise ValueError(
            "At least one objective tolerance must be positive."
        )

    for name, value in (
        ("max_iterations", max_iterations),
        ("check_interval", check_interval),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < 1
        ):
            raise ValueError(
                f"{name} must be a positive integer."
            )

    epsilon = float(epsilon)
    max_iterations = int(max_iterations)
    check_interval = int(check_interval)

    with _enable_x64():
        x = jnp.asarray(samples, dtype=jnp.float64)
        y = jnp.asarray(
            reference_samples, dtype=jnp.float64
        )

        if x.ndim != 2 or y.ndim != 2:
            raise ValueError(
                "Sample collections must have shape (N, d)."
            )

        if x.shape != y.shape:
            raise ValueError(
                "Sample collections must have matching shapes."
            )

        if x.shape[0] < 1 or x.shape[1] < 1:
            raise ValueError(
                "Sample collections must be nonempty."
            )

        if not (
            bool(jnp.all(jnp.isfinite(x)))
            and bool(jnp.all(jnp.isfinite(y)))
        ):
            raise ValueError(
                "Sample collections must contain finite values."
            )

        states = (
            _TransportState(
                cdistSQ(x, y), epsilon, max_iterations
            ),
            _TransportState(
                cdistSQ(x, x), epsilon, max_iterations
            ),
            _TransportState(
                cdistSQ(y, y), epsilon, max_iterations
            ),
        )

        for state in states:
            state.initialize(check_interval)

        xy, xx, yy = states

        while True:
            lower = xy.lower - 0.5 * (
                xx.upper + yy.upper
            )

            upper = xy.upper - 0.5 * (
                xx.lower + yy.lower
            )

            value = lower + 0.5 * (upper - lower)
            error = 0.5 * (upper - lower)

            if (
                not all(np.isfinite(
                    [lower, upper, value, error]
                ))
                or error < 0
            ):
                raise SinkhornNumericalError(
                    "Invalid Sinkhorn divergence bounds."
                )

            converged = (
                error <= objective_atol
                + objective_rtol * abs(value)
            )

            candidates = [
                (weight * state.gap, index)
                for index, (weight, state) in enumerate(
                    zip((1.0, 0.5, 0.5), states)
                )
                if state.remaining > 0
            ]

            if converged:
                return float(value)

            if not candidates:
                tolerance = (
                    objective_atol
                    + objective_rtol * abs(value)
                )
                raise SinkhornNumericalError(
                    "Sinkhorn did not converge within the iteration budget; "
                    f"objective error bound = {error:.3e}, "
                    f"required tolerance = {tolerance:.3e}."
                )

            _, index = max(candidates)

            states[index].refine(check_interval)
