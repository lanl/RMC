import os, sys
import numpy as np
import json
from functools import partial
from typing import Dict

import jax
import jax.numpy as jnp

from io_utils import (
    ConfigMA, 
    load_ConfigMA, 
    load_json, 
    get_activation_function, 
    get_schedule_function, 
    get_schedule_diffusion_function,
)
from density_targets import build_density_class

from rmc import (
    BaseLogDensity, 
    DenoisingDiffusionSampler, 
    HMC, 
    LiouvilleFlow, 
    PathIntegralSampler,
    RWMH,
    SMC, 
    SVGD
)

from rmc.metrics.evaluation_counts import get_evaluation_counts
from rmc.utils.density import LogDensityPath, LogDensityPosterior
from rmc.utils.packed_distributions import PackedMultivariateNormal

def build_initial_distribution(mean0: float, std0: float, dim: int):
    """Build the initial distribution for sampling."""
    mean0_arr = mean0 * jnp.ones((1, dim))
    cov0_arr = jnp.diagflat((std0**2 * jnp.ones((dim,)))).reshape((1, dim, dim))
    initialdist = partial(jax.random.multivariate_normal, mean=mean0_arr, cov=cov0_arr)
    return initialdist

def build_classical_reference(config):
    """Build a normalized Gaussian reference for SMC or SVGD."""
    mean = float(config.get('mean0', 0.0))
    std = float(config.get('std0', 1.0))
    dim = config['dim']

    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError(
            'Gaussian reference requires a finite mean '
            'and a finite positive standard deviation.'
        )

    return PackedMultivariateNormal(
        mean * jnp.ones((1, dim)),
        std**2 * jnp.eye(dim).reshape((1, dim, dim)),
    )


def construct_sampling_object_and_override_conf(method: str, sampler_config: Dict, Dcl: BaseLogDensity):
    overrides = {}
    if method in ("hmc", "rwmh"):
        overrides["density_cl"] = Dcl
        overrides["sample_shape"] = tuple((sampler_config["nsamples"], sampler_config["dim"]))
        overrides["initial_sampler_cl"] = build_initial_distribution(
                    mean0=sampler_config["mean0"], std0=sampler_config["std0"], dim=sampler_config["dim"]
        )
        # Override configuration
        sampler_config.update(overrides)
        # Create sampler object
        if method == "hmc":
            smp_obj = HMC(sampler_config)
        else:
            smp_obj = RWMH(sampler_config)
    elif method == "smc":
        overrides["density_cl"] = Dcl
        if not isinstance(Dcl, (LogDensityPath, LogDensityPosterior)):
            overrides['initial_sampler_cl'] = build_classical_reference(
                sampler_config
            )
        overrides["sample_shape"] = tuple((sampler_config["nsamples"], sampler_config["dim"]))
        nsamples = sampler_config["nsamples"]
        T = sampler_config["T"]
        # Define tempering
        sched = jnp.linspace(0, 1, T + 1)
        tempering_fn = lambda tstep: sched[tstep]   
        overrides["tempering_fn"] = tempering_fn
        # Override configuration
        sampler_config.update(overrides)
        # Create sampler object
        smp_obj = SMC(nsamples, T, sampler_config)
    elif method == "svgd":
        nsamples = sampler_config["nsamples"]
        overrides["density_cl"] = Dcl
        if not isinstance(Dcl, (LogDensityPath, LogDensityPosterior)):
            overrides['initial_sampler_cl'] = build_classical_reference(
                sampler_config
            )
        overrides["sample_shape"] = tuple((sampler_config["nsamples"], sampler_config["dim"]))
        # Override configuration
        sampler_config.update(overrides)
        # Create sampler object
        smp_obj = SVGD(nsamples, sampler_config)
    elif method == "lfis":
        overrides["activation_func"] = get_activation_function(sampler_config["activation_func"])
        schedule = get_schedule_function(sampler_config["schedule"])
        # Override configuration
        sampler_config.update(overrides)
        # Create sampler object
        smp_obj = LiouvilleFlow(sampler_config, Dcl, schedule)
    elif method == "pis":
        overrides["activation_func"] = get_activation_function(sampler_config["activation_func"])
        h = sampler_config["h"]
        T = sampler_config["T"]
        # Override configuration
        sampler_config.update(overrides)
        # Create sampler object
        smp_obj = PathIntegralSampler(sampler_config, Dcl, h, T)
    elif method == "dds":
        overrides["activation_func"] = get_activation_function(sampler_config["activation_func"])
        sigma = sampler_config["sigma"]
        K = sampler_config["K"]
        beta_schedule = get_schedule_diffusion_function(sampler_config["beta_schedule"])
        # Override configuration
        sampler_config.update(overrides)
        # Create sampler object
        smp_obj = DenoisingDiffusionSampler(sampler_config, Dcl, sigma, K, beta_schedule)
    else:
        print(f"Error: Unknown method '{method}'", file=sys.stderr)
        sys.exit(1)

    return smp_obj

def save_eval_counts(path, tgt, countdict):
    # Save to file
    fname = path / f"counts_{tgt}.json"
    with open(fname, "w") as f:
        json.dump(countdict, f, indent=3)



NORMALIZATION_METADATA = {
    "smc": ("ratio", "sequential_importance_sampling"),
    "lfis": ("ratio", "thermodynamic_integration"),
    "pis": ("absolute", "path_importance_sampling"),
    "dds": ("absolute", "path_importance_sampling"),
}


def validate_sampling_diagnostics(method, samples, log_weights, sampler):
    """Validate terminal diagnostics before writing sampling artifacts."""
    if method not in NORMALIZATION_METADATA:
        return None, None

    if log_weights is None:
        raise ValueError(f"{method}: missing terminal log-weights")

    weights = np.asarray(log_weights)

    if weights.shape != (samples.shape[0],):
        raise ValueError(
            f"{method}: expected one log-weight per terminal particle; "
            f"got shape {weights.shape}"
        )

    if np.any(np.isnan(weights) | np.isposinf(weights)):
        raise ValueError(f"{method}: log-weights contain NaN or +inf")

    if not np.any(np.isfinite(weights)):
        raise ValueError(f"{method}: log-weights have zero total mass")

    estimate = getattr(sampler, "log_z_estimate", None)

    if estimate is None:
        raise ValueError(f"{method}: missing log-normalizer estimate")

    estimate = np.asarray(estimate)

    if estimate.ndim != 0 or not np.isfinite(estimate):
        raise ValueError(
            f"{method}: log-normalizer estimate must be a finite scalar"
        )

    estimate_type, estimator = NORMALIZATION_METADATA[method]

    normalization = {
        "log_z_estimate": float(estimate),
        "estimate_type": estimate_type,
        "estimator": estimator,
    }

    return weights, normalization


def save_sampling_diagnostics(path, tgt, log_weights, normalization):
    """Persist diagnostics or remove stale optional artifacts."""
    weights_path = path / f"log_weights_{tgt}.npy"
    normalization_path = path / f"normalization_{tgt}.json"

    if log_weights is None:
        weights_path.unlink(missing_ok=True)
    else:
        np.save(weights_path, log_weights)

    if normalization is None:
        normalization_path.unlink(missing_ok=True)
    else:
        with normalization_path.open("w") as f:
            json.dump(normalization, f, indent=3, allow_nan=False)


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

        # Construct sampling object
        smp_obj = construct_sampling_object_and_override_conf(config.method, smp_conf, Dcl)
        print(f"{config.method} object constructed") 

        # Train model if applicable
        if hasattr(smp_obj, "train"):
            print(f"Training {config.method} model for {tgt}")
            smp_obj.train()

        # Run sampler
        samples = None
        log_weights = None

        if config.method in ("hmc", "rwmh", "smc", "svgd"):
            samples = np.array(smp_obj.sample())

            if config.method == "smc":
                log_weights = smp_obj.logw

        elif config.method == "lfis":
            key = jax.random.PRNGKey(smp_conf["seed"])
            key, subkey = jax.random.split(key)
            withw = True

            particle_path_, log_weights, _ = smp_obj.sample(
                smp_conf["nsamples"], withw, subkey
            )
            samples = np.array(particle_path_[-1])

        elif config.method in ("pis", "dds"):
            key = jax.random.PRNGKey(smp_conf["seed"])
            key, subkey = jax.random.split(key)

            particle_path_, log_weights = smp_obj.sample(
                smp_conf["nsamples"],
                subkey,
                return_log_weights=True,
            )
            samples = np.array(particle_path_[-1])

        # Validate and save sampling artifacts
        if samples is not None:
            log_weights, normalization = validate_sampling_diagnostics(
                config.method, samples, log_weights, smp_obj
            )

            evalcounts = get_evaluation_counts(smp_obj)

            print(f"Collected samples: {samples.shape}")
            os.makedirs(smp_conf["root_path"], exist_ok=True)

            np.save(
                smp_conf["root_path"] / f"samples_{tgt}.npy",
                samples,
            )

            save_eval_counts(
                smp_conf["root_path"], tgt, evalcounts
            )

            save_sampling_diagnostics(
                smp_conf["root_path"], tgt,
                log_weights, normalization,
            )



if __name__ == "__main__":
    main()