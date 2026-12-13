"""Reproduce benchmark Sinkhorn convergence difficulties."""

import jax.numpy as jnp

from density_targets import build_density_class
from run_metrics import generate_reference_samples
from rmc.metrics.sinkhorn import sinkhorn_divergence


def main():
    for name in [
        "iso_10D",
        "aniso_10D",
        "funnel",
        "gmm_2D_9",
    ]:
        target = build_density_class(name)

        x = generate_reference_samples(
            target, 16, seed=2026
        )
        y = generate_reference_samples(
            target, 16, seed=2027
        )

        cost = jnp.sum(
            (x[:, None, :] - y[None, :, :])**2,
            axis=-1,
        )

        print(f"\n===== {name} =====")
        print("Cost min:", float(cost.min()))
        print("Cost median:", float(jnp.median(cost)))
        print("Cost max:", float(cost.max()))

        for budget in [1000, 5000, 20000]:
            try:
                value = sinkhorn_divergence(
                    x, y, max_iterations=budget
                )
                print(budget, float(value))
            except RuntimeError as error:
                print(budget, str(error))


if __name__ == "__main__":
    main()
