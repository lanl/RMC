import json

import jax
import jax.numpy as jnp
import numpy as np

from rmc.metrics.evaluation_counts import get_evaluation_counts
from rmc.modules.sampler import RWMH


class GaussianTarget:
    def log_target_proposal(self, q, tempering):
        return -0.5 * jnp.sum(q**2, axis=1)


CHAINS = 16
DIMENSION = 2
ITERATIONS = 5000
BURN_IN = 1000
SCALES = (0.25, 1.0, 2.0)


def main():
    results = []

    for step_size in SCALES:
        config = {
            "seed": 42,
            "sample_shape": (CHAINS, DIMENSION),
            "initial_sampler_cl": lambda key, shape: jax.random.normal(
                key, shape=shape + (DIMENSION,)
            ),
            "maxiter": ITERATIONS,
            "step_size": step_size,
            "log_freq": ITERATIONS + 1,
            "density_cl": GaussianTarget(),
        }

        sampler = RWMH(config)
        sampler.sample()

        trajectory = np.stack(
            [np.asarray(state) for state in sampler.qall],
            axis=1,
        )
        retained = trajectory[:, BURN_IN:, :]

        means = retained.mean(axis=(0, 1))
        second_moments = (retained**2).mean(axis=(0, 1))

        acceptance = float(sampler.acceptances) / (CHAINS * ITERATIONS)
        counts = get_evaluation_counts(sampler)

        assert counts["total"]["density"] == CHAINS * (ITERATIONS + 1)
        assert counts["total"]["gradient"] == 0
        assert counts["total"]["hvp"] == 0

        result = {
            "step_size": step_size,
            "acceptance_rate": acceptance,
            "coordinate_means": means.tolist(),
            "coordinate_second_moments": second_moments.tolist(),
            "evaluation_counts": counts,
        }
        results.append(result)

        print(json.dumps(result, indent=2))

    with open("experiments/rwmh_validation/results.json", "w") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
