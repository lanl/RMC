"""Regression tests for JSON serialization of benchmark metrics."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from rmc.test.test_metric_applicability import (
    modules,
    configure_pipeline,
)


TARGET = "test_target"


def output_file(path):
    return path / f"eval_metrics_{TARGET}.json"


def save_and_read(metrics, path, values):
    metrics.save_eval_metrics(path, TARGET, values)
    return json.loads(output_file(path).read_text())


@pytest.mark.parametrize(
    "value,expected,expected_type",
    [
        (7, 7, int),
        (1.25, 1.25, float),
        (np.int64(7), 7, int),
        (np.float32(1.25), 1.25, float),
        (jnp.asarray(7), 7, int),
        (jnp.asarray(1.25), 1.25, float),
    ],
    ids=[
        "python_integer",
        "python_float",
        "numpy_integer",
        "numpy_float",
        "jax_integer",
        "jax_float",
    ],
)
def test_scalar_serialization(
    modules, tmp_path, value, expected, expected_type
):
    _, metrics = modules

    result = save_and_read(
        metrics, tmp_path, {"value": value}
    )

    assert result["value"] == expected
    assert type(result["value"]) is expected_type


@pytest.mark.parametrize(
    "value,expected",
    [
        (np.array([2.0]), [2.0]),
        (jnp.array([1.0, 2.0]), [1.0, 2.0]),
        (
            np.array([[1, 2], [3, 4]]),
            [[1, 2], [3, 4]],
        ),
        (
            jnp.arange(8).reshape(2, 2, 2),
            [[[0, 1], [2, 3]], [[4, 5], [6, 7]]],
        ),
        (np.array([], dtype=np.float32), []),
    ],
    ids=[
        "singleton_vector",
        "vector",
        "matrix",
        "rank_three",
        "empty_vector",
    ],
)
def test_array_serialization(
    modules, tmp_path, value, expected
):
    _, metrics = modules

    result = save_and_read(
        metrics, tmp_path, {"value": value}
    )

    assert result["value"] == expected

    actual_shape = np.asarray(result["value"]).shape
    assert actual_shape == value.shape


def test_large_integer_precision(modules, tmp_path):
    _, metrics = modules

    count = 2**53 + 1

    result = save_and_read(
        metrics,
        tmp_path,
        {"total_density": np.asarray(count)},
    )

    assert type(result["total_density"]) is int
    assert result["total_density"] == count


def test_mixed_metric_dictionary(modules, tmp_path):
    _, metrics = modules

    values = {
        "mmd": jnp.asarray(-0.125),
        "importance_ess": jnp.asarray(5.5),
        "total_gradient": np.asarray(123456),
        "probabilities": jnp.array([0.25, 0.75]),
        "matrix": np.array([[1.0, 2.0]]),
    }

    result = save_and_read(
        metrics, tmp_path, values
    )

    assert result == {
        "mmd": -0.125,
        "importance_ess": 5.5,
        "total_gradient": 123456,
        "probabilities": [0.25, 0.75],
        "matrix": [[1.0, 2.0]],
    }

    assert type(result["total_gradient"]) is int


@pytest.mark.parametrize(
    "bad_value", [np.nan, np.inf, -np.inf]
)
@pytest.mark.parametrize(
    "as_array", [False, True]
)
def test_nonfinite_metric_rejected(
    modules, tmp_path, bad_value, as_array
):
    _, metrics = modules

    if as_array:
        value = np.array([0.0, bad_value])
    else:
        value = np.asarray(bad_value)

    with pytest.raises(ValueError):
        metrics.save_eval_metrics(
            tmp_path, TARGET, {"value": value}
        )

    assert not output_file(tmp_path).exists()


def test_invalid_metrics_preserve_previous_output(
    modules, tmp_path
):
    _, metrics = modules

    path = output_file(tmp_path)
    original = '{"mmd": 0.25}\n'
    path.write_text(original)

    with pytest.raises(ValueError):
        metrics.save_eval_metrics(
            tmp_path,
            TARGET,
            {
                "mmd": np.asarray(0.5),
                "invalid": np.asarray(np.nan),
            },
        )

    assert path.read_text() == original


def test_string_output_path(modules, tmp_path):
    _, metrics = modules

    metrics.save_eval_metrics(
        str(tmp_path),
        TARGET,
        {"mmd": np.asarray(0.25)},
    )

    result = json.loads(
        output_file(tmp_path).read_text()
    )

    assert result == {"mmd": 0.25}


def test_gmm_pipeline_serialization(
    modules, monkeypatch, tmp_path
):
    targets, metrics = modules

    name = "gmm_2D_9"
    target = targets.build_density_class(name)

    output, samples = configure_pipeline(
        modules,
        monkeypatch,
        tmp_path,
        name,
        target,
    )

    # Use one particle at each mode center.
    samples = np.asarray(target.means)

    np.save(
        output / f"samples_{name}.npy",
        samples,
    )

    def distributional_metrics(x, y):
        assert x.shape == y.shape == (9, 2)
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

    assert isinstance(result["probabilities"], list)
    assert len(result["probabilities"]) == 10

    np.testing.assert_allclose(
        result["probabilities"],
        [1.0 / 9.0] * 9 + [0.0],
        rtol=1e-6,
        atol=1e-7,
    )

    assert result["coverage"] == 1.0
    assert result["outside_mass"] == 0.0
    assert result["mmd"] == 0.25

    assert np.isfinite(result["tv"])
    assert 0.0 <= result["tv"] <= 1.0
    assert np.isfinite(result["logd_generated_mean"])
    assert np.isfinite(result["reference_log_z"])
