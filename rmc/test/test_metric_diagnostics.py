"""Regression tests for persisted metric diagnostics."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from rmc.test.test_metric_applicability import (
    modules,
    configure_pipeline,
)


TARGET = "test_target"


def save_weights(path, log_weights, target=TARGET):
    np.save(
        path / f"log_weights_{target}.npy",
        np.asarray(log_weights),
    )


def make_counts():
    return {
        "training": {
            "density": 101,
            "gradient": 203,
            "hvp": 307,
        },
        "sampling": {
            "density": 11,
            "gradient": 23,
            "hvp": 37,
        },
        "total": {
            "density": 112,
            "gradient": 226,
            "hvp": 344,
        },
    }


def save_counts(path, counts, target=TARGET):
    (path / f"counts_{target}.json").write_text(
        json.dumps(counts)
    )


def flatten_counts(counts):
    return {
        f"{phase}_{operation}": value
        for phase, operations in counts.items()
        for operation, value in operations.items()
    }


@pytest.mark.parametrize(
    "log_weights,expected",
    [
        ([0.0, 0.0, 0.0], 3.0),
        (np.log([1.0, 2.0, 3.0]), 18.0 / 7.0),
        ([-np.inf, 0.0, -np.inf], 1.0),
        (100.0 + np.log([1.0, 2.0, 3.0]), 18.0 / 7.0),
    ],
    ids=[
        "uniform",
        "nonuniform",
        "zero_weights",
        "shifted",
    ],
)
def test_importance_metric(
    modules, tmp_path, log_weights, expected
):
    _, metrics = modules

    save_weights(tmp_path, log_weights)

    result = metrics.compute_importance_metrics(
        tmp_path, TARGET, 3
    )

    assert set(result) == {"importance_ess"}

    np.testing.assert_allclose(
        result["importance_ess"],
        expected,
        rtol=1e-4,
        atol=1e-6,
    )


def test_missing_weights(modules, tmp_path):
    _, metrics = modules

    assert metrics.compute_importance_metrics(
        tmp_path, TARGET, 3
    ) == {}


@pytest.mark.parametrize(
    "log_weights",
    [
        [0.0, 1.0],
        [[0.0], [1.0], [2.0]],
        [np.nan, 0.0, 0.0],
        [np.inf, 0.0, 0.0],
        [-np.inf, -np.inf, -np.inf],
    ],
    ids=[
        "count_mismatch",
        "shape_mismatch",
        "nan",
        "positive_infinity",
        "zero_mass",
    ],
)
def test_invalid_weights(
    modules, tmp_path, log_weights
):
    _, metrics = modules

    save_weights(tmp_path, log_weights)

    with pytest.raises(ValueError):
        metrics.compute_importance_metrics(
            tmp_path, TARGET, 3
        )


@pytest.mark.parametrize(
    "classical", [False, True]
)
def test_evaluation_count_metrics(
    modules, tmp_path, classical
):
    _, metrics = modules

    counts = make_counts()

    if classical:
        counts["training"] = {
            operation: 0
            for operation in counts["training"]
        }

        counts["total"] = counts["sampling"].copy()

    save_counts(tmp_path, counts)

    result = metrics.compute_evaluation_count_metrics(
        tmp_path, TARGET
    )

    assert result == flatten_counts(counts)


def test_missing_counts(modules, tmp_path):
    _, metrics = modules

    assert metrics.compute_evaluation_count_metrics(
        tmp_path, TARGET
    ) == {}


@pytest.mark.parametrize(
    "defect",
    [
        "missing_phase",
        "missing_operation",
        "negative",
        "noninteger",
        "inconsistent_total",
    ],
)
def test_invalid_counts(
    modules, tmp_path, defect
):
    _, metrics = modules

    counts = make_counts()

    if defect == "missing_phase":
        del counts["training"]

    elif defect == "missing_operation":
        del counts["sampling"]["gradient"]

    elif defect == "negative":
        counts["training"]["density"] = -1

    elif defect == "noninteger":
        counts["training"]["density"] = 101.5

    elif defect == "inconsistent_total":
        counts["total"]["density"] += 1

    save_counts(tmp_path, counts)

    with pytest.raises(ValueError):
        metrics.compute_evaluation_count_metrics(
            tmp_path, TARGET
        )


@pytest.mark.parametrize(
    "name", ["iso_10D", "DW-4"]
)
def test_diagnostics_pipeline(
    modules, monkeypatch, tmp_path, name
):
    targets, metrics = modules

    target = targets.build_density_class(name)

    output, samples = configure_pipeline(
        modules, monkeypatch, tmp_path, name, target
    )

    log_weights = np.log(
        np.arange(1.0, 9.0)
    )

    save_weights(output, log_weights, name)

    counts = make_counts()
    save_counts(output, counts, name)

    def distributional_metrics(x, y):
        if name == "DW-4":
            pytest.fail(
                "Reference-dependent metric called "
                "for unsupported target"
            )

        assert x.shape == y.shape

        return {"mmd": jnp.asarray(0.25)}

    monkeypatch.setattr(
        metrics,
        "compute_metrics",
        distributional_metrics,
    )

    metrics.main()

    result = json.loads(
        (output / f"eval_metrics_{name}.json").read_text()
    )

    np.testing.assert_allclose(
        result["importance_ess"],
        36.0**2 / 204.0,
        rtol=1e-5,
    )

    for key, value in flatten_counts(counts).items():
        assert result[key] == value

    assert np.isfinite(result["logd_generated_mean"])

    if name == "iso_10D":
        assert result["mmd"] == 0.25
        assert result["reference_log_z"] == 0.0
        assert "logd_signed_difference" in result
        assert "logd_absolute_error" in result

    else:
        assert "mmd" not in result
        assert "reference_log_z" not in result
        assert "logd_signed_difference" not in result
        assert "logd_absolute_error" not in result
