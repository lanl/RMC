"""Script to load generated samples and compute and store metrics."""

import sys
import numpy as np
import json

from pathlib import Path
from numbers import Integral

import jax
import jax.numpy as jnp

from rmc import BaseLogDensity

from rmc.metrics.observables import moment_errors
from rmc.metrics.normalization import log_z_error
from rmc.metrics.importance import importance_ess
from rmc.metrics.evaluation_counts import OPERATIONS
from rmc.metrics.mmd import mmd_squared
from rmc.metrics.wasserstein import wasserstein
from rmc.metrics.sinkhorn import (
    SinkhornNumericalError,
    sinkhorn_divergence,
)

from rmc.metrics.density import (
    mean_log_density,
    log_density_difference,
    log_density_error,
)

from rmc.metrics.modes import (
    discrete_tv, intermode_mass, mode_coverage, mode_region_probabilities,
)

from io_utils import (
    ConfigMA, 
    load_ConfigMA, 
    load_json, 
)

from density_targets import (
    build_density_class,
    get_reference_log_z,
    NormND,
    NormMix2D,
    FunnelDensity,
)

REFERENCE_STREAM_TAG = 0x524546


class ReferenceUnavailableError(NotImplementedError):
    """Direct reference generation is unavailable for the target."""
    pass


def generate_reference_samples(
    target_density: BaseLogDensity, nsamples: int, seed=0
):
    """Generate a reproducible direct iid target reference ensemble."""
    if (
        isinstance(nsamples, bool)
        or not isinstance(nsamples, Integral)
        or nsamples <= 0
    ):
        raise ValueError("Reference sample count must be a positive integer.")

    if not isinstance(target_density, (NormND, NormMix2D, FunnelDensity)):
        raise ReferenceUnavailableError(
            f'No direct iid reference sampler for {type(target_density).__name__}.'
        )

    key = jax.random.fold_in(
        jax.random.key(seed), REFERENCE_STREAM_TAG
    )

    return target_density.sample_target(key, int(nsamples))


def compute_importance_metrics(
    output_path: Path | str,
    target_name: str,
    nsamples: int,
):
    """Evaluate available terminal importance-weight diagnostics."""
    path = Path(output_path) / f'log_weights_{target_name}.npy'

    if not path.exists():
        return {}

    log_weights = np.load(path, allow_pickle=False)

    if log_weights.shape != (nsamples,):
        raise ValueError(
            f'Expected one log-weight per terminal particle: {path}; '
            f'expected {(nsamples,)}, got {log_weights.shape}'
        )

    return {
        "importance_ess": importance_ess(
            log_weights, log_weights=True
        )
    }


def compute_evaluation_count_metrics(
    output_path: Path | str,
    target_name: str,
):
    """Expose the persisted target-evaluation count snapshot."""
    path = Path(output_path) / f'counts_{target_name}.json'

    if not path.exists():
        return {}

    with path.open() as f:
        counts = json.load(f)

    if not isinstance(counts, dict):
        raise ValueError(f'Invalid evaluation counts: {path}')

    results = {}

    for phase in ('training', 'sampling', 'total'):
        phase_counts = counts.get(phase)

        if not isinstance(phase_counts, dict):
            raise ValueError(
                f'Missing or invalid {phase} counts: {path}'
            )

        for operation in OPERATIONS:
            value = phase_counts.get(operation)

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(
                    f'Invalid {phase} {operation} count: {path}'
                )

            results[f'{phase}_{operation}'] = np.asarray(value)

    for operation in OPERATIONS:
        expected = (
            counts['training'][operation]
            + counts['sampling'][operation]
        )

        if counts['total'][operation] != expected:
            raise ValueError(
                f'Inconsistent total {operation} count: {path}'
            )

    return results


def compute_normalization_metrics(
    target_density: BaseLogDensity,
    output_path: Path | str,
    target_name: str,
):
    """Evaluate available target normalization diagnostics.

    Relative estimates use the benchmark convention of a
    normalized initial density and intended target endpoint.
    """
    results = {}
    reference = get_reference_log_z(target_density)

    if reference is not None:
        results["reference_log_z"] = np.asarray(reference)

    path = Path(output_path) / f'normalization_{target_name}.json'

    if not path.exists():
        return results

    with path.open() as f:
        metadata = json.load(f)

    if not isinstance(metadata, dict):
        raise ValueError(f'Invalid normalization metadata: {path}')

    estimate = metadata.get('log_z_estimate')

    if (
        isinstance(estimate, bool)
        or not isinstance(estimate, (int, float))
        or not np.isfinite(estimate)
    ):
        raise ValueError(
            f'Expected a finite scalar log_z_estimate: {path}'
        )

    if metadata.get('estimate_type') not in ('ratio', 'absolute'):
        raise ValueError(f'Invalid normalization estimate type: {path}')

    results["log_z_estimate"] = np.asarray(estimate)

    if reference is not None:
        results["log_z_error"] = np.asarray(
            log_z_error(estimate, reference)
        )

    return results


def compute_metrics(
    samples: jax.Array,
    reference_samples: jax.Array,
    *,
    sinkhorn_parameters=None,
):
    # Compare first and raw second moments.
    results = {}
    errors = moment_errors(samples, reference_samples)
    results["mean_error"] = errors["mean"]
    results["second_moment_error"] = errors["second_moment"]
    # Compute maximum mean discrepancy with Gaussian kernel
    results["mmd"] = mmd_squared(samples, reference_samples)
    # Compute empirical Wasserstein distance (p=2)
    results["wasserstein"] = wasserstein(samples, reference_samples)
    # Compute sinkhorn divergence
    parameters = (
        {} if sinkhorn_parameters is None
        else sinkhorn_parameters
    )

    try:
        results["sinkhorn"] = sinkhorn_divergence(
            samples, reference_samples, **parameters
        )
    except SinkhornNumericalError as error:
        print(f"Warning: Sinkhorn omitted: {error}", file=sys.stderr)
       
    return results

def compute_logdensity_metrics(samples: jax.Array, reference_samples: jax.Array | None, target_density: BaseLogDensity):

    results = {}

    results["logd_generated_mean"] = mean_log_density(samples, target_density.log_target)
    if reference_samples is not None:
        results["logd_signed_difference"] = log_density_difference(
            samples,
            reference_samples,
            target_density.log_target,
        )
        results["logd_absolute_error"] = log_density_error(
            samples,
            reference_samples,
            target_density.log_target,
        )

    return results

def compute_multimodal_metrics(samples: jax.Array, reference_samples: jax.Array | None, centers: jax.Array, radius: float):

    results = {}

    results["probabilities"] = mode_region_probabilities(samples, centers, radius)
    if reference_samples is not None:
        results["tv"] = discrete_tv(samples, reference_samples, centers, radius)
    results["coverage"] = mode_coverage(samples, centers, radius)
    results["outside_mass"] = intermode_mass(samples, centers, radius)

    return results

def save_eval_metrics(path: Path | str, tgt: str, metricsdict: dict):
    """Serialize numeric metrics while preserving types and array shapes."""
    serializable = {
        key: np.asarray(value).tolist()
        for key, value in metricsdict.items()
    }

    payload = json.dumps(
        serializable,
        indent=3,
        allow_nan=False,
    )

    fname = Path(path) / f'eval_metrics_{tgt}.json'
    fname.write_text(payload)


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.json"

    try:
        config: ConfigMA = load_ConfigMA(config_path)
    except (FileNotFoundError, ValueError, KeyError, TypeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    for tgt in config.targets:
        # Build target density
        print(f"Target: {tgt}")
        Dcl = build_density_class(tgt)

        # Read configuration for sampling method
        config_name = f"config_{tgt}.json"
        print(f"Reading configuration for {tgt} from {config_name}")
        config_path = config.path_configs / config_name
        smp_conf = load_json(config_path)
        smp_conf["root_path"] = config.path_out / tgt

        # Read samples
        samples = jnp.array(np.load(smp_conf["root_path"] / f"samples_{tgt}.npy"))
        print(f"Shape of samples read: {samples.shape}")
        if samples.ndim > 2:
            # Get final slice
            final_slice = samples[(-1,) * (samples.ndim - 2)]
            samples = final_slice
        print(f"Shape of samples (without paths): {samples.shape}")

        # Compute set of metrics
        nsamples = samples.shape[0]
        reference_seed = smp_conf.get('reference_seed', 0)
        try:
            reference_samples = generate_reference_samples(
                Dcl, nsamples, seed=reference_seed
            )
        except ReferenceUnavailableError as error:
            print(f'Reference unavailable: {error}')
            reference_samples = None

        evalmetrics = {}

        if reference_samples is not None:
            print(f'Shape of samples generated: {reference_samples.shape}')
            if "sinkhorn" in smp_conf:
                parameters = smp_conf["sinkhorn"]

                if not isinstance(parameters, dict):
                    raise ValueError("sinkhorn configuration must be an object.")

                evalmetrics.update(
                    compute_metrics(
                        samples,
                        reference_samples,
                        sinkhorn_parameters=parameters,
                    )
                )
            else:
                evalmetrics.update(
                    compute_metrics(samples, reference_samples)
                )

        # Compute metrics that need reference samples and target distribution
        evalmetrics.update(compute_logdensity_metrics(samples, reference_samples, Dcl))
        if tgt == "gmm_2D_9":
            # Compute metrics for multimodal targets
            evalmmm = compute_multimodal_metrics(samples, reference_samples, Dcl.means, np.sqrt(Dcl.sigma2))
            evalmetrics.update(evalmmm)

        # Evaluate available normalization diagnostics.
        evalmetrics.update(
            compute_normalization_metrics(
                Dcl, smp_conf["root_path"], tgt
            )
        )

        # Evaluate available importance and cost diagnostics.
        evalmetrics.update(
            compute_importance_metrics(
                smp_conf["root_path"], tgt, nsamples
            )
        )
        evalmetrics.update(
            compute_evaluation_count_metrics(
                smp_conf["root_path"], tgt
            )
        )

        # Save metrics
        save_eval_metrics(smp_conf["root_path"], tgt, evalmetrics)
    

if __name__ == "__main__":
    main()
