"""RWMH integration regressions for the meta-analysis pipeline."""

import importlib
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmc.modules.sampler import RWMH
from rmc.utils.density import LogDensityPath


ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "meta_analysis"

SEED = 2026
N = 8
K = 3


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(META))
    monkeypatch.chdir(ROOT)

    analysis = importlib.import_module("run_analysis")
    targets = importlib.import_module("density_targets")
    metrics = importlib.import_module("run_metrics")

    return analysis, targets, metrics


def make_config(dim):
    return {
        "seed": SEED,
        "nsamples": N,
        "dim": dim,
        "sample_shape": [N, dim],
        "maxiter": K,
        "step_size": 0.1,
        "mean0": 0.2,
        "std0": 0.7,
        "log_freq": K + 1,
    }


def make_expected_sampler(target, config):
    dim = config["dim"]

    reference_config = dict(config)
    reference_config["density_cl"] = target
    reference_config["sample_shape"] = (N, dim)

    def initial_sampler(key, shape):
        return (
            config["mean0"]
            + config["std0"]
            * jax.random.normal(
                key, shape=shape + (dim,)
            )
        )

    reference_config["initial_sampler_cl"] = initial_sampler

    return RWMH(reference_config)


@pytest.mark.parametrize(
    "name", ["iso_10D", "funnel", "gmm_2D_9"]
)
def test_rwmh_construction(modules, name):
    analysis, targets, _ = modules

    target = targets.build_density_class(name)
    config = make_config(target.dim)

    sampler = analysis.construct_sampling_object_and_override_conf(
        "rwmh", config.copy(), target
    )

    assert isinstance(sampler, RWMH)
    assert sampler.D_cl is target
    assert sampler.maxiter == K
    assert sampler.step_size == 0.1
    assert sampler.tempering is None
    assert sampler.config["sample_shape"] == (
        N, target.dim
    )


@pytest.mark.parametrize(
    "name", ["iso_10D", "funnel", "gmm_2D_9"]
)
def test_rwmh_initialization(modules, name):
    analysis, targets, _ = modules

    target = targets.build_density_class(name)
    config = make_config(target.dim)

    sampler = analysis.construct_sampling_object_and_override_conf(
        "rwmh", config.copy(), target
    )

    key = jax.random.PRNGKey(SEED)
    _, subkey = jax.random.split(key)

    actual = sampler.draw_initial_sample(key)

    if isinstance(target, LogDensityPath):
        expected = target.initial.rvs(
            subkey, shape=(N,)
        )
    else:
        expected = (
            config["mean0"]
            + config["std0"]
            * jax.random.normal(
                subkey, shape=(N, target.dim)
            )
        )

    assert actual.shape == (N, target.dim)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "name", ["iso_10D", "funnel", "gmm_2D_9"]
)
def test_rwmh_pipeline(
    modules, monkeypatch, tmp_path, name
):
    analysis, targets, metrics = modules

    target = targets.build_density_class(name)
    config = make_config(target.dim)

    path_configs = tmp_path / "configs"
    path_out = tmp_path / "out"
    output = path_out / name

    path_configs.mkdir()
    output.mkdir(parents=True)

    method_config = tmp_path / "config.json"

    method_config.write_text(
        json.dumps({
            "targets": [name],
            "method": "rwmh",
            "path_configs": str(path_configs),
            "path_out": str(path_out),
        })
    )

    (path_configs / f"config_{name}.json").write_text(
        json.dumps(config)
    )

    # Simulate stale optional artifacts from an earlier run.
    weights_path = output / f"log_weights_{name}.npy"
    normalization_path = output / f"normalization_{name}.json"

    np.save(weights_path, np.zeros(N))
    normalization_path.write_text("{}")

    expected_sampler = make_expected_sampler(
        target, config
    )

    expected = np.asarray(expected_sampler.sample())

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_analysis.py", str(method_config)],
    )

    analysis.main()

    saved = np.load(output / f"samples_{name}.npy")

    assert saved.shape == (N, target.dim)
    assert np.all(np.isfinite(saved))

    np.testing.assert_allclose(
        saved, expected, rtol=1e-6, atol=1e-6
    )

    counts = json.loads(
        (output / f"counts_{name}.json").read_text()
    )

    expected_counts = {
        "training": {
            "density": 0,
            "gradient": 0,
            "hvp": 0,
        },
        "sampling": {
            "density": N * (K + 1),
            "gradient": 0,
            "hvp": 0,
        },
        "total": {
            "density": N * (K + 1),
            "gradient": 0,
            "hvp": 0,
        },
    }

    assert counts == expected_counts
    assert not weights_path.exists()
    assert not normalization_path.exists()

    # Isolate deferred numerical distributional metrics.
    def distributional_metrics(samples, reference):
        assert samples.shape == reference.shape
        return {"mmd": jnp.asarray(0.25)}

    monkeypatch.setattr(
        metrics,
        "compute_metrics",
        distributional_metrics,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_metrics.py", str(method_config)],
    )

    metrics.main()

    result = json.loads(
        (output / f"eval_metrics_{name}.json").read_text()
    )

    assert result["mmd"] == 0.25
    assert np.isfinite(result["logd_generated_mean"])
    assert np.isfinite(result["reference_log_z"])

    assert result["total_density"] == N * (K + 1)
    assert type(result["total_density"]) is int
    assert result["total_gradient"] == 0
    assert result["total_hvp"] == 0

    assert "importance_ess" not in result
    assert "log_z_estimate" not in result
    assert "log_z_error" not in result

    if name == "gmm_2D_9":
        assert len(result["probabilities"]) == 10

        np.testing.assert_allclose(
            sum(result["probabilities"]),
            1.0,
            atol=1e-6,
        )

        assert 0.0 <= result["coverage"] <= 1.0
        assert 0.0 <= result["tv"] <= 1.0
