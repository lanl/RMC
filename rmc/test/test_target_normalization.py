"""Exact target normalizers and normalization metric conventions."""

import importlib
from pathlib import Path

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


def assert_log_z(actual, expected):
    assert np.ndim(actual) == 0
    assert np.isfinite(actual)

    np.testing.assert_allclose(
        actual, expected, rtol=1e-6, atol=2e-6
    )


@pytest.mark.parametrize(
    "name",
    ["iso_10D", "aniso_10D", "funnel", "gmm_2D_9"],
)
def test_benchmark_reference_log_z(modules, name):
    targets, _ = modules

    target = targets.build_density_class(name)

    expected = 0.0

    if name == "gmm_2D_9":
        expected = np.log1p(target.eps)

    assert_log_z(
        targets.get_reference_log_z(target),
        expected,
    )


def test_parameterized_gaussian_log_z(modules):
    targets, _ = modules

    target = targets.NormND(
        jnp.array([[0.5, -0.7]]),
        jnp.array([
            [1.5, 0.2],
            [0.2, 0.8],
        ]).reshape(1, 2, 2),
    )

    assert_log_z(
        targets.get_reference_log_z(target),
        0.0,
    )


@pytest.mark.parametrize("std", [0.5, 4.0])
def test_parameterized_funnel_log_z(modules, std):
    targets, _ = modules

    target = targets.FunnelDensity(
        dim=3,
        x0_stddev=std,
        initial_mean=jnp.full((1, 3), 2.0),
        initial_cov=(
            0.25 * jnp.eye(3).reshape(1, 3, 3)
        ),
    )

    assert_log_z(
        targets.get_reference_log_z(target),
        0.0,
    )


def make_mixture(targets, weights, eps):
    return targets.NormMix2D(
        means=jnp.array([
            [-3.0, 0.0],
            [0.0, 3.0],
            [3.0, -3.0],
        ]),
        sigma2=0.16,
        weights=jnp.asarray(weights),
        eps=eps,
    )


@pytest.mark.parametrize(
    "weights,eps",
    [
        ([1.0, 1.0, 1.0], 1e-12),
        ([1.0, 3.0, 0.0], 0.25),
        ([0.1, 0.2, 0.7], 1e-12),
        ([10.0, 20.0, 30.0], 0.5),
    ],
)
def test_mixture_reference_log_z(
    modules, weights, eps
):
    targets, _ = modules

    target = make_mixture(targets, weights, eps)

    expected = np.log(
        np.mean(np.asarray(weights) + eps)
    )

    assert_log_z(
        targets.get_reference_log_z(target),
        expected,
    )


@pytest.mark.parametrize(
    "scale", [0.01, 2.0, 100.0]
)
def test_mixture_log_z_scaling(modules, scale):
    targets, _ = modules

    weights = np.array([1.0, 3.0, 0.5])
    eps = 0.25

    original = make_mixture(
        targets, weights, eps
    )

    scaled = make_mixture(
        targets, scale * weights, scale * eps
    )

    original_log_z = targets.get_reference_log_z(
        original
    )

    scaled_log_z = targets.get_reference_log_z(
        scaled
    )

    assert_log_z(
        scaled_log_z - original_log_z,
        np.log(scale),
    )

    x = jnp.array([
        [-1.0, 0.2],
        [0.4, 1.3],
        [2.0, -1.0],
    ])

    np.testing.assert_allclose(
        scaled.log_target(x) - original.log_target(x),
        np.log(scale),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize(
    "name", ["logistic_sonar", "DW-4", "LJ-13"]
)
def test_unknown_reference_log_z(modules, name):
    targets, _ = modules

    target = targets.build_density_class(name)

    assert targets.get_reference_log_z(target) is None


@pytest.mark.parametrize(
    "method,estimate_type,estimator",
    [
        ("smc", "ratio", "sequential_importance_sampling"),
        ("lfis", "ratio", "thermodynamic_integration"),
        ("pis", "absolute", "path_importance_sampling"),
        ("dds", "absolute", "path_importance_sampling"),
    ],
)
def test_normalization_metric(
    modules, tmp_path, method, estimate_type, estimator
):
    import json

    targets, metrics = modules

    target = make_mixture(
        targets, [1.0, 3.0, 0.0], 0.25
    )

    estimate = 0.7
    reference = np.log(4.75 / 3.0)

    path = tmp_path / "normalization_test_target.json"

    path.write_text(json.dumps({
        "log_z_estimate": estimate,
        "estimate_type": estimate_type,
        "estimator": estimator,
    }))

    result = metrics.compute_normalization_metrics(
        target, tmp_path, "test_target"
    )

    assert set(result) == {
        "log_z_estimate",
        "reference_log_z",
        "log_z_error",
    }

    assert_log_z(result["log_z_estimate"], estimate)
    assert_log_z(result["reference_log_z"], reference)
    assert_log_z(
        result["log_z_error"],
        abs(estimate - reference),
    )


def test_normalization_missing_estimate(modules, tmp_path):
    targets, metrics = modules

    target = targets.build_density_class("iso_10D")

    result = metrics.compute_normalization_metrics(
        target, tmp_path, "test_target"
    )

    assert result == {"reference_log_z": 0.0}


def test_normalization_unknown_reference(modules, tmp_path):
    import json

    targets, metrics = modules

    target = targets.build_density_class("DW-4")

    path = tmp_path / "normalization_test_target.json"

    path.write_text(json.dumps({
        "log_z_estimate": -1.2,
        "estimate_type": "absolute",
        "estimator": "path_importance_sampling",
    }))

    result = metrics.compute_normalization_metrics(
        target, tmp_path, "test_target"
    )

    assert set(result) == {"log_z_estimate"}
    assert_log_z(result["log_z_estimate"], -1.2)


def test_normalization_no_information(modules, tmp_path):
    targets, metrics = modules

    target = targets.build_density_class("DW-4")

    result = metrics.compute_normalization_metrics(
        target, tmp_path, "test_target"
    )

    assert result == {}


@pytest.mark.parametrize(
    "estimate",
    [float("nan"), float("inf"), [0.1, 0.2]],
)
def test_normalization_invalid_estimate(
    modules, tmp_path, estimate
):
    import json

    targets, metrics = modules

    target = targets.build_density_class("iso_10D")

    path = tmp_path / "normalization_test_target.json"

    path.write_text(json.dumps({
        "log_z_estimate": estimate,
        "estimate_type": "absolute",
        "estimator": "path_importance_sampling",
    }))

    with pytest.raises(ValueError):
        metrics.compute_normalization_metrics(
            target, tmp_path, "test_target"
        )


def test_normalization_pipeline_integration(
    modules, monkeypatch, tmp_path
):
    import json
    from types import SimpleNamespace

    targets, metrics = modules

    name = "iso_10D"
    target = targets.build_density_class(name)

    output = tmp_path / name
    output.mkdir()

    np.save(
        output / f"samples_{name}.npy",
        np.zeros((8, 10), dtype=np.float32),
    )

    (output / f"normalization_{name}.json").write_text(
        json.dumps({
            "log_z_estimate": -0.75,
            "estimate_type": "absolute",
            "estimator": "path_importance_sampling",
        })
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
        metrics, "build_density_class", lambda name: target
    )

    monkeypatch.setattr(
        metrics,
        "compute_metrics",
        lambda x, y: {"mmd": jnp.asarray(0.25)},
    )

    monkeypatch.setattr(
        metrics,
        "compute_logdensity_metrics",
        lambda x, y, density: {},
    )

    metrics.main()

    result = json.loads(
        (output / f"eval_metrics_{name}.json").read_text()
    )

    assert result == {
        "mmd": 0.25,
        "log_z_estimate": -0.75,
        "reference_log_z": 0.0,
        "log_z_error": 0.75,
    }
