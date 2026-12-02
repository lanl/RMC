import jax
import jax.numpy as jnp
import numpy as np

from density_targets import DW4_BASIS, build_density_class, dw4_energy
from rmc.modules.sampler import HMC
from rmc.utils.packed_distributions import PackedMultivariateNormal


def make_target():
    return build_density_class("DW-4")


def test_basis():
    np.testing.assert_allclose(
        DW4_BASIS.T @ DW4_BASIS,
        jnp.eye(3),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        jnp.sum(DW4_BASIS, axis=0),
        jnp.zeros(3),
        atol=1e-6,
    )


def test_centering_and_inverse():
    target = make_target()
    z = jax.random.normal(jax.random.key(1), (16, 6))

    x = target.to_particle_coordinates(z)

    assert x.shape == (16, 4, 2)
    np.testing.assert_allclose(
        jnp.sum(x, axis=1),
        jnp.zeros((16, 2)),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        target.from_particle_coordinates(x),
        z,
        atol=1e-6,
    )


def test_energy_and_batch_independence():
    target = make_target()
    z = jax.random.normal(jax.random.key(2), (8, 6))
    x = target.to_particle_coordinates(z)

    expected = jnp.array(
        [-dw4_energy(x[i], target.a, target.b, target.c, target.d0, target.tau) for i in range(8)]
    )

    actual = target.log_target(z)

    assert actual.shape == (8,)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    single = target.log_target(z[0])
    assert single.shape == ()
    np.testing.assert_allclose(single, actual[0], rtol=1e-5)


def test_physical_symmetries():
    target = make_target()
    z = jax.random.normal(jax.random.key(3), (6,))
    x = target.to_particle_coordinates(z)

    base = dw4_energy(x, target.a, target.b, target.c, target.d0, target.tau)

    shifted = x + jnp.array([2.0, -1.0])
    permuted = x[jnp.array([2, 0, 3, 1])]

    theta = 0.7
    rotation = jnp.array(
        [
            [jnp.cos(theta), -jnp.sin(theta)],
            [jnp.sin(theta), jnp.cos(theta)],
        ]
    )
    rotated = x @ rotation.T

    for candidate in (shifted, permuted, rotated):
        energy = dw4_energy(
            candidate,
            target.a,
            target.b,
            target.c,
            target.d0,
            target.tau,
        )
        np.testing.assert_allclose(energy, base, rtol=1e-5, atol=1e-5)


def test_gradient():
    target = make_target()
    z = jnp.array([0.3, -0.5, 1.2, 0.7, -0.8, 0.4])

    grad = jax.grad(target.log_target)(z)

    assert grad.shape == (6,)
    assert bool(jnp.all(jnp.isfinite(grad)))

    step = 1e-2
    finite_difference = []
    for i in range(6):
        basis = jnp.eye(6)[i]
        finite_difference.append(
            (target.log_target(z + step * basis) - target.log_target(z - step * basis)) / (2 * step)
        )

    np.testing.assert_allclose(
        grad,
        jnp.array(finite_difference),
        rtol=2e-2,
        atol=2e-2,
    )


def test_hmc_smoke():
    target = make_target()
    initial = PackedMultivariateNormal(
        jnp.zeros((1, 6)),
        jnp.eye(6).reshape((1, 6, 6)),
    )

    config = {
        "seed": 10,
        "sample_shape": (4, 6),
        "initial_sampler_cl": initial,
        "maxiter": 3,
        "numleapfrog": 4,
        "step_size": 0.01,
        "log_freq": 10,
        "density_cl": target,
    }

    sampler = HMC(config)
    states = sampler.sample()

    assert states.shape == (4, 6)
    assert bool(jnp.all(jnp.isfinite(states)))

    positions = target.to_particle_coordinates(states)
    np.testing.assert_allclose(
        jnp.sum(positions, axis=1),
        jnp.zeros((4, 2)),
        atol=1e-6,
    )
