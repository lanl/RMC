"""Regression tests for particle-specific sampling metrics."""

import numpy as np
import pytest

from rmc.metrics.particles import (
    geometric_wasserstein,
    interparticle_distances,
    interparticle_tv,
    interparticle_wasserstein,
)


def line_particles(z):
    """Two centered planar particles separated by distance z."""
    z = np.asarray(z)
    x = np.zeros((z.shape[0], 2, 2))
    x[:, 0, 0] = -z[:, 0] / 2
    x[:, 1, 0] = z[:, 0] / 2
    return x


def unpack_four(z):
    return np.asarray(z).reshape(-1, 4, 2)


def unpack_thirteen(z):
    return np.asarray(z).reshape(-1, 13, 3)


def test_interparticle_distances():
    z = np.array([[2.0], [4.0]])

    distances = interparticle_distances(z, line_particles)

    np.testing.assert_allclose(distances, [[2.0], [4.0]])


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
def test_interparticle_wasserstein_analytical(p):
    x = np.array([[2.0], [6.0]])
    y = np.array([[4.0], [10.0]])

    expected = ((2.0**p + 4.0**p) / 2) ** (1 / p)

    value = interparticle_wasserstein(
        x, y, line_particles, p=p
    )

    assert float(value) == pytest.approx(expected, rel=1e-6)


def test_interparticle_tv_analytical():
    x = np.array([[1.0], [2.0], [4.0], [6.0]])
    y = np.array([[1.0], [4.0], [5.0], [6.0]])

    value = interparticle_tv(
        x, y, line_particles, [0, 3, 7]
    )

    assert value == pytest.approx(0.25)


def test_identical_samples():
    x = np.array([[2.0], [6.0]])

    assert float(
        interparticle_wasserstein(x, x, line_particles)
    ) == pytest.approx(0.0)

    assert interparticle_tv(
        x, x, line_particles, [0, 3, 7]
    ) == pytest.approx(0.0)

    assert geometric_wasserstein(
        x, x, line_particles
    ) == pytest.approx(0.0, abs=1e-12)


def test_geometric_wasserstein_analytical():
    x = np.array([[2.0], [6.0]])
    y = np.array([[10.0], [4.0]])

    value = geometric_wasserstein(x, y, line_particles)

    assert value == pytest.approx(np.sqrt(5.0))


def test_exact_symmetry_invariance():
    rng = np.random.default_rng(42)

    x = rng.normal(size=(3, 4, 2))
    x -= x.mean(axis=1, keepdims=True)

    y = np.empty_like(x)

    for i in range(len(x)):
        rotation, _ = np.linalg.qr(rng.normal(size=(2, 2)))

        if i == 0:
            rotation[:, 0] *= -1

        y[i] = x[i, rng.permutation(4)] @ rotation

    y = y[::-1]

    z = x.reshape(3, 8)
    w = y.reshape(3, 8)

    assert geometric_wasserstein(
        z, w, unpack_four
    ) == pytest.approx(0.0, abs=1e-10)

    assert float(
        interparticle_wasserstein(z, w, unpack_four)
    ) == pytest.approx(0.0, abs=1e-6)


def test_approximate_alignment_generic_lj13():
    rng = np.random.default_rng(43)

    x = rng.normal(size=(2, 13, 3))
    x -= x.mean(axis=1, keepdims=True)

    y = np.empty_like(x)

    for i in range(len(x)):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))

        y[i] = x[i, rng.permutation(13)] @ rotation

    z = x.reshape(2, 39)
    w = y[::-1].reshape(2, 39)

    value = geometric_wasserstein(
        z, w, unpack_thirteen, alignment="approximate"
    )

    assert value == pytest.approx(0.0, abs=1e-10)


def test_approximate_alignment_upper_bound_and_symmetry():
    rng = np.random.default_rng(44)

    x = rng.normal(size=(3, 4, 2))
    y = rng.normal(size=(3, 4, 2))

    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)

    z = x.reshape(3, 8)
    w = y.reshape(3, 8)

    exact = geometric_wasserstein(z, w, unpack_four)

    approximate = geometric_wasserstein(
        z, w, unpack_four, alignment="approximate"
    )

    reverse = geometric_wasserstein(
        w, z, unpack_four, alignment="approximate"
    )

    assert approximate >= exact - 1e-10
    assert approximate == pytest.approx(reverse, abs=1e-10)


def test_sample_order_invariance():
    x = np.array([[1.0], [4.0], [6.0]])
    y = np.array([[2.0], [5.0], [8.0]])

    value = geometric_wasserstein(x, y, line_particles)

    reversed_value = geometric_wasserstein(
        x[::-1], y[::-1], line_particles
    )

    assert value == pytest.approx(reversed_value)


def test_transform_called_for_both_clouds():
    calls = []

    def transform(z):
        calls.append(np.shape(z))
        return line_particles(z)

    x = np.array([[1.0], [2.0]])
    y = np.array([[3.0], [4.0]])

    interparticle_wasserstein(x, y, transform)

    assert calls == [(2, 1), (2, 1)]


@pytest.mark.parametrize("target_name,dim,n,d", [
    ("DW_4", 6, 4, 2),
    ("LJ_13", 36, 13, 3),
])
def test_actual_target_transform(target_name, dim, n, d, monkeypatch):
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "meta_analysis"))

    from meta_analysis import density_targets

    target = getattr(density_targets, target_name)

    rng = np.random.default_rng(45)
    z = rng.normal(size=(2, dim))

    x = np.asarray(target.to_particle_coordinates(z))

    assert x.shape == (2, n, d)

    i, j = np.triu_indices(n, k=1)
    expected = np.linalg.norm(x[:, i] - x[:, j], axis=-1)

    result = interparticle_distances(
        z, target.to_particle_coordinates
    )

    assert result.shape == (2, n * (n - 1) // 2)
    np.testing.assert_allclose(result, expected, rtol=1e-6)

    alignment = "exact" if n == 4 else "approximate"

    value = geometric_wasserstein(
        z,
        z,
        target.to_particle_coordinates,
        alignment=alignment,
    )

    assert value == pytest.approx(0.0, abs=1e-10)


def test_invalid_histogram_range():
    x = np.array([[2.0]])
    y = np.array([[4.0]])

    with pytest.raises(ValueError):
        interparticle_tv(x, y, line_particles, [0, 3])


def test_invalid_bin_edges():
    x = np.array([[2.0]])

    with pytest.raises(ValueError):
        interparticle_tv(x, x, line_particles, [0, 3, 2])


def test_invalid_sample_shape():
    with pytest.raises(ValueError):
        interparticle_distances(
            np.array([1.0, 2.0]), line_particles
        )


def test_invalid_transform():
    with pytest.raises(ValueError):
        interparticle_distances(
            np.ones((2, 1)), lambda x: x
        )


def test_unequal_sample_counts():
    with pytest.raises(ValueError):
        interparticle_wasserstein(
            np.ones((2, 1)),
            np.ones((3, 1)),
            line_particles,
        )


def test_nonfinite_samples():
    with pytest.raises(ValueError):
        interparticle_distances(
            np.array([[np.nan]]), line_particles
        )


def test_invalid_geometric_order():
    x = np.array([[2.0]])

    with pytest.raises(ValueError):
        geometric_wasserstein(
            x, x, line_particles, p=0.5
        )


def test_large_exact_alignment_rejected():
    x = np.zeros((1, 39))

    with pytest.raises(ValueError, match="six particles"):
        geometric_wasserstein(x, x, unpack_thirteen)


def test_invalid_alignment_method():
    x = np.array([[2.0]])

    with pytest.raises(ValueError):
        geometric_wasserstein(
            x, x, line_particles, alignment="unknown"
        )
