"""Regression tests for reference-independent benchmark metrics."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    root = Path(__file__).resolve().parents[2]

    monkeypatch.syspath_prepend(
        str(root / "meta_analysis")
    )

    monkeypatch.chdir(root)

    targets = importlib.import_module("density_targets")
    metrics = importlib.import_module("run_metrics")

    return targets, metrics


def configure_pipeline(
    modules, monkeypatch, tmp_path, name, target
):
    _, metrics = modules

    output = tmp_path / name
    output.mkdir()

    samples = np.random.default_rng(2026).normal(
        size=(8, target.dim)
    ).astype(np.float32)

    np.save(
        output / f"samples_{name}.npy",
        samples,
    )

    config = SimpleNamespace(
        targets=[name],
        method="pis",
        path_configs=tmp_path,
        path_out=tmp_path,
    )

    monkeypatch.setattr(
        metrics, "load_ConfigMA", lambda path: config
    )

    monkeypatch.setattr(
        metrics, "load_json", lambda path: {}
    )

    monkeypatch.setattr(
        metrics,
        "build_density_class",
        lambda name: target,
    )

    return output, jnp.asarray(samples)


@pytest.mark.parametrize(
    "name", ["logistic_sonar", "DW-4", "LJ-13"]
)
def test_pipeline_without_reference(
    modules, monkeypatch, tmp_path, name
):
    targets, metrics = modules

    target = targets.build_density_class(name)

    output, samples = configure_pipeline(
        modules, monkeypatch, tmp_path, name, target
    )

    (output / f"normalization_{name}.json").write_text(
        json.dumps({
            "log_z_estimate": -1.25,
            "estimate_type": "absolute",
            "estimator": "path_importance_sampling",
        })
    )

    def unexpected_distributional_metric(*args):
        pytest.fail(
            "Reference-dependent metric called without reference"
        )

    monkeypatch.setattr(
        metrics,
        "compute_metrics",
        unexpected_distributional_metric,
    )

    metrics.main()

    result = json.loads(
        (output / f"eval_metrics_{name}.json").read_text()
    )

    assert set(result) == {
        "logd_generated_mean",
        "log_z_estimate",
    }

    expected_mean = jnp.mean(
        jax.vmap(target.log_target)(samples)
    )

    assert np.isfinite(expected_mean)

    np.testing.assert_allclose(
        result["logd_generated_mean"],
        expected_mean,
        rtol=1e-5,
        atol=1e-5,
    )

    assert result["log_z_estimate"] == -1.25


def test_logdensity_without_reference(modules):
    targets, metrics = modules

    target = targets.build_density_class("iso_10D")

    samples = jnp.arange(
        30, dtype=jnp.float32
    ).reshape(3, 10) / 10

    result = metrics.compute_logdensity_metrics(
        samples, None, target
    )

    assert set(result) == {"logd_generated_mean"}

    expected = -0.5 * jnp.mean(
        jnp.sum(samples**2, axis=1)
        + 10 * jnp.log(2 * jnp.pi)
    )

    np.testing.assert_allclose(
        result["logd_generated_mean"],
        expected,
        rtol=1e-6,
    )


def test_multimodal_without_reference(modules):
    _, metrics = modules

    centers = jnp.array([
        [0.0, 0.0],
        [2.0, 0.0],
        [4.0, 0.0],
    ])

    samples = jnp.array([
        [0.0, 0.0],
        [0.1, 0.1],
        [2.0, 0.0],
        [8.0, 8.0],
    ])

    result = metrics.compute_multimodal_metrics(
        samples, None, centers, 0.25
    )

    assert set(result) == {
        "probabilities",
        "coverage",
        "outside_mass",
    }

    np.testing.assert_allclose(
        result["probabilities"],
        [0.5, 0.25, 0.0, 0.25],
    )

    np.testing.assert_allclose(
        result["coverage"], 2.0 / 3.0
    )

    np.testing.assert_allclose(
        result["outside_mass"], 0.25
    )


@pytest.mark.parametrize(
    "error_type",
    [RuntimeError, NotImplementedError, ValueError],
)
def test_unexpected_reference_failure_propagates(
    modules, monkeypatch, tmp_path, error_type
):
    targets, metrics = modules

    name = "iso_10D"
    target = targets.build_density_class(name)

    output, _ = configure_pipeline(
        modules, monkeypatch, tmp_path, name, target
    )

    def failing_reference(*args, **kwargs):
        raise error_type("Unexpected reference failure")

    monkeypatch.setattr(
        metrics,
        "generate_reference_samples",
        failing_reference,
    )

    with pytest.raises(
        error_type, match="Unexpected reference failure"
    ):
        metrics.main()

    assert not (
        output / f"eval_metrics_{name}.json"
    ).exists()
