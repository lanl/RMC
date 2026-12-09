"""Distributional diagnostics for particle configurations."""

from itertools import permutations

import numpy as np
from scipy.optimize import linear_sum_assignment

from rmc.metrics.wasserstein import wasserstein


def _particle_coordinates(samples, to_particle_coordinates):
    """Validate reduced samples and reconstruct particle configurations."""
    z = np.asarray(samples)

    if z.ndim != 2 or min(z.shape) == 0:
        raise ValueError("Samples must have nonempty shape (N, D)")

    if not np.all(np.isfinite(z)):
        raise ValueError("Samples must be finite")

    x = np.asarray(to_particle_coordinates(samples), dtype=float)

    if (
        x.ndim != 3
        or x.shape[0] != z.shape[0]
        or x.shape[1] < 2
        or x.shape[2] < 1
    ):
        raise ValueError(
            "Transform must return particle coordinates of shape (N, n, d)"
        )

    if not np.all(np.isfinite(x)):
        raise ValueError("Particle coordinates must be finite")

    return x


def _paired_coordinates(
    samples,
    reference_samples,
    to_particle_coordinates,
):
    """Reconstruct two equally sized empirical particle distributions."""
    if np.shape(samples) != np.shape(reference_samples):
        raise ValueError("Sample collections must have matching shapes")

    x = _particle_coordinates(samples, to_particle_coordinates)
    y = _particle_coordinates(reference_samples, to_particle_coordinates)

    if x.shape != y.shape:
        raise ValueError("Transformed particle collections must match")

    return x, y


def _distances(x):
    """Unique pairwise distances within each particle configuration."""
    i, j = np.triu_indices(x.shape[1], k=1)
    return np.linalg.norm(x[:, i, :] - x[:, j, :], axis=-1)


def interparticle_distances(samples, to_particle_coordinates):
    """Return pairwise particle distances, shape (N, n*(n-1)//2)."""
    x = _particle_coordinates(samples, to_particle_coordinates)
    return _distances(x)


def interparticle_wasserstein(
    samples,
    reference_samples,
    to_particle_coordinates,
    p=2.0,
):
    """Wasserstein distance between pooled interparticle distances."""
    x, y = _paired_coordinates(
        samples,
        reference_samples,
        to_particle_coordinates,
    )

    dx = _distances(x).reshape(-1, 1)
    dy = _distances(y).reshape(-1, 1)

    return wasserstein(dx, dy, p=p)


def interparticle_tv(
    samples,
    reference_samples,
    to_particle_coordinates,
    bin_edges,
):
    """Histogram TV between pooled interparticle distances."""
    x, y = _paired_coordinates(
        samples,
        reference_samples,
        to_particle_coordinates,
    )

    edges = np.asarray(bin_edges, dtype=float)

    if (
        edges.ndim != 1
        or edges.size < 2
        or np.any(np.isnan(edges))
        or not np.all(edges[1:] > edges[:-1])
    ):
        raise ValueError("Bin edges must be strictly increasing")

    dx = _distances(x).ravel()
    dy = _distances(y).ravel()

    if (
        min(dx.min(), dy.min()) < edges[0]
        or max(dx.max(), dy.max()) > edges[-1]
    ):
        raise ValueError("Histogram bins must cover all particle distances")

    hx, _ = np.histogram(dx, bins=edges)
    hy, _ = np.histogram(dy, bins=edges)

    px = hx / dx.size
    py = hy / dy.size

    return float(0.5 * np.sum(np.abs(px - py)))


def _exact_alignment(x, y, perms):
    """Minimize over all permutations and orthogonal transformations."""
    yp = y[perms]

    u, _, vh = np.linalg.svd(
        np.swapaxes(yp, -1, -2) @ x,
        full_matrices=False,
    )

    rotations = u @ vh
    residual = x[None, :, :] - yp @ rotations

    costs = np.sum(residual**2, axis=(-2, -1))

    return float(np.sqrt(np.min(costs)))


def _distance_signatures(x):
    """Sorted distances from each particle to all other particles."""
    delta = x[:, None, :] - x[None, :, :]
    return np.sort(np.linalg.norm(delta, axis=-1), axis=-1)


def _approximate_alignment(x, y, max_iterations):
    """Align configurations using signatures and alternating minimization."""
    sx = _distance_signatures(x)
    sy = _distance_signatures(y)

    signature_cost = np.sum(
        (sx[:, None, :] - sy[None, :, :]) ** 2,
        axis=-1,
    )

    _, perm = linear_sum_assignment(signature_cost)

    best = np.inf

    for iteration in range(max_iterations + 1):
        yp = y[perm]

        u, _, vh = np.linalg.svd(
            yp.T @ x,
            full_matrices=False,
        )

        rotation = u @ vh
        residual = x - yp @ rotation
        best = min(best, np.linalg.norm(residual))

        if iteration == max_iterations:
            break

        aligned = y @ rotation

        cost = np.sum(
            (x[:, None, :] - aligned[None, :, :]) ** 2,
            axis=-1,
        )

        _, new_perm = linear_sum_assignment(cost)

        if np.array_equal(new_perm, perm):
            break

        perm = new_perm

    return float(best)


def geometric_wasserstein(
    samples,
    reference_samples,
    to_particle_coordinates,
    p=2.0,
    alignment="exact",
    max_alignment_iterations=20,
):
    """Wasserstein discrepancy modulo particle permutations and O(d).

    Exact alignment enumerates permutations and solves orthogonal
    Procrustes problems. It is restricted to at most six particles.

    Approximate alignment uses distance signatures followed by
    alternating assignment and Procrustes alignment. It is evaluated
    in both directions and the smaller alignment cost is retained.

    Approximate alignment provides an upper bound on the exact
    quotient ground distance, up to numerical precision. It is not
    guaranteed to define a metric.
    """
    if not np.isfinite(p) or p < 1:
        raise ValueError("Wasserstein order must be finite and at least 1")

    if alignment not in ("exact", "approximate"):
        raise ValueError("Unknown alignment method")

    if (
        isinstance(max_alignment_iterations, bool)
        or not isinstance(max_alignment_iterations, (int, np.integer))
        or max_alignment_iterations < 1
    ):
        raise ValueError("Alignment iterations must be a positive integer")

    x, y = _paired_coordinates(
        samples,
        reference_samples,
        to_particle_coordinates,
    )

    nsamples, nparticles, _ = x.shape

    if alignment == "exact":
        if nparticles > 6:
            raise ValueError(
                "Exact alignment supports at most six particles; "
                "explicitly request approximate alignment"
            )

        perms = np.asarray(list(permutations(range(nparticles))))

    cost = np.empty((nsamples, nsamples), dtype=float)

    for i in range(nsamples):
        for j in range(nsamples):
            if alignment == "exact":
                distance = _exact_alignment(x[i], y[j], perms)
            else:
                distance = min(
                    _approximate_alignment(
                        x[i], y[j], max_alignment_iterations
                    ),
                    _approximate_alignment(
                        y[j], x[i], max_alignment_iterations
                    ),
                )

            cost[i, j] = distance**p

    rows, cols = linear_sum_assignment(cost)

    return float(np.mean(cost[rows, cols]) ** (1.0 / p))
