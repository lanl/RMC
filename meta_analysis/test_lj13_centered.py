import jax
import jax.numpy as jnp
import numpy as np
import pytest

from density_targets import LJ13_BASIS, build_density_class, lj_energy
from rmc.modules.sampler import HMC
from rmc.utils.packed_distributions import PackedMultivariateNormal


def make_target():
    return build_density_class("LJ-13")


def reference_configuration():
    angles = 2 * jnp.pi * jnp.arange(13) / 13
    positions = jnp.stack(
        [
            3.0 * jnp.cos(angles),
            3.0 * jnp.sin(angles),
            0.2 * jnp.cos(2.0 * angles),
        ],
        axis=-1,
    )
    return positions - jnp.mean(positions, axis=0)


def test_basis():
    np.testing.assert_allclose(
        LJ13_BASIS.T @ LJ13_BASIS,
        jnp.eye(12),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        jnp.sum(LJ13_BASIS, axis=0),
        jnp.zeros(12),
        atol=1e-6,
    )


def test_centering_and_inverse():
    target = make_target()
    z = jax.random.normal(jax.random.key(1), (8, 36))
    x = target.to_particle_coordinates(z)

    assert x.shape == (8, 13, 3)
    np.testing.assert_allclose(
        jnp.sum(x, axis=1),
        jnp.zeros((8, 3)),
        atol=2e-6,
    )
    np.testing.assert_allclose(
        target.from_particle_coordinates(x),
        z,
        atol=2e-6,
    )

    shifted = x + jnp.array([2.0, -3.0, 1.0])
    np.testing.assert_allclose(
        target.from_particle_coordinates(shifted),
        z,
        atol=3e-6,
    )


def test_energy_and_batch_independence():
    target = make_target()
    z0 = target.from_particle_coordinates(reference_configuration())
    noise = 0.02 * jax.random.normal(jax.random.key(2), (5, 36))
    z = z0[None, :] + noise

    x = target.to_particle_coordinates(z)

    expected = jnp.array(
        [
            -lj_energy(x[i], target.epsilon, target.sigma) - 0.5 * target.kappa * jnp.sum(z[i] ** 2)
            for i in range(5)
        ]
    )

    actual = target.log_target(z)

    assert actual.shape == (5,)
    assert bool(jnp.all(jnp.isfinite(actual)))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    single = target.log_target(z[0])
    assert single.shape == ()
    np.testing.assert_allclose(single, actual[0], rtol=1e-5)


def test_physical_symmetries():
    target = make_target()
    x = reference_configuration()

    def total_energy(positions):
        relative = positions - jnp.mean(positions, axis=0)
        return lj_energy(positions, target.epsilon, target.sigma) + 0.5 * target.kappa * jnp.sum(
            relative**2
        )

    base = total_energy(x)
    translated = x + jnp.array([2.0, -1.0, 3.0])
    permuted = jnp.roll(x, shift=3, axis=0)

    theta = 0.7
    rotation = jnp.array(
        [
            [jnp.cos(theta), -jnp.sin(theta), 0.0],
            [jnp.sin(theta), jnp.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotated = x @ rotation.T

    for candidate in (translated, permuted, rotated):
        np.testing.assert_allclose(
            total_energy(candidate),
            base,
            rtol=1e-5,
            atol=1e-5,
        )


def test_gradient():
    target = make_target()
    z = target.from_particle_coordinates(reference_configuration())

    gradient = jax.grad(target.log_target)(z)
    assert gradient.shape == (36,)
    assert bool(jnp.all(jnp.isfinite(gradient)))

    h = 1e-2
    for i in (0, 7, 18, 35):
        direction = jnp.eye(36)[i]
        finite_difference = (
            target.log_target(z + h * direction) - target.log_target(z - h * direction)
        ) / (2 * h)

        np.testing.assert_allclose(
            gradient[i],
            finite_difference,
            rtol=2e-2,
            atol=2e-2,
        )


def test_invalid_confinement():
    from density_targets import LJ_13

    with pytest.raises(ValueError):
        LJ_13(epsilon=1.0, sigma=1.0, kappa=0.0)


def test_hmc_smoke():
    target = make_target()
    z0 = target.from_particle_coordinates(reference_configuration())

    initial = PackedMultivariateNormal(
        z0.reshape((1, 36)),
        (0.01**2) * jnp.eye(36).reshape((1, 36, 36)),
    )

    config = {
        "seed": 10,
        "sample_shape": (3, 36),
        "initial_sampler_cl": initial,
        "maxiter": 2,
        "numleapfrog": 3,
        "step_size": 0.001,
        "log_freq": 10,
        "density_cl": target,
    }

    sampler = HMC(config)
    states = sampler.sample()

    assert states.shape == (3, 36)
    assert bool(jnp.all(jnp.isfinite(states)))
    assert bool(jnp.all(jnp.isfinite(target.log_target(states))))

    x = target.to_particle_coordinates(states)
    np.testing.assert_allclose(
        jnp.mean(x, axis=1),
        jnp.zeros((3, 3)),
        rtol=0,
        atol=1e-6,
    )


def test_confinement_gradient():
    target = make_target()
    z = target.from_particle_coordinates(reference_configuration())

    def pair_log_density(v):
        x = target.to_particle_coordinates(v)
        return -lj_energy(x, target.epsilon, target.sigma)

    total_grad = jax.grad(target.log_target)(z)
    pair_grad = jax.grad(pair_log_density)(z)

    np.testing.assert_allclose(
        total_grad - pair_grad,
        -target.kappa * z,
        rtol=1e-4,
        atol=1e-4,
    )
