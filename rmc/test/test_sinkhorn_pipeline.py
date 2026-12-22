"""Regression tests for Sinkhorn integration into benchmark metrics."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from rmc.metrics.sinkhorn import SinkhornNumericalError
from rmc.test.test_metric_applicability import (
    modules,
    configure_pipeline,
)


@pytest.fixture
def samples():
    x = jnp.array([[0.0], [1.0], [2.0]])
    return x, x + 0.1


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"epsilon": 0.5},
        {
            "epsilon": 0.75,
            "objective_atol": 0.002,
            "objective_rtol": 0.005,
            "max_iterations": 2000,
            "check_interval": 100,
        },
    ],
)
def test_parameter_forwarding(
    modules, monkeypatch, samples, parameters
):
    _, metrics = modules

    calls = []

    def probe(x, y, **kwargs):
        calls.append(kwargs)
        return 0.25

    monkeypatch.setattr(metrics, "sinkhorn_divergence", probe)

    result = metrics.compute_metrics(
        *samples, sinkhorn_parameters=parameters
    )

    assert calls == [parameters]
    assert result["sinkhorn"] == 0.25

    assert set(result) == {
        "mean_error",
        "second_moment_error",
        "mmd",
        "wasserstein",
        "sinkhorn",
    }


def test_numerical_failure_isolation(
    modules, monkeypatch, samples, capsys
):
    _, metrics = modules

    def fail(*args, **kwargs):
        raise SinkhornNumericalError("Injected numerical failure")

    monkeypatch.setattr(metrics, "sinkhorn_divergence", fail)

    result = metrics.compute_metrics(*samples)

    assert set(result) == {
        "mean_error",
        "second_moment_error",
        "mmd",
        "wasserstein",
    }

    assert "Injected numerical failure" in capsys.readouterr().err


@pytest.mark.parametrize(
    "error_type", [RuntimeError, ValueError, TypeError]
)
def test_unexpected_failure_propagates(
    modules, monkeypatch, samples, error_type
):
    _, metrics = modules

    def fail(*args, **kwargs):
        raise error_type("Unexpected failure")

    monkeypatch.setattr(metrics, "sinkhorn_divergence", fail)

    with pytest.raises(error_type, match="Unexpected failure"):
        metrics.compute_metrics(*samples)


def test_real_solver(modules, samples):
    _, metrics = modules

    result = metrics.compute_metrics(
        *samples,
        sinkhorn_parameters={
            "epsilon": 0.5,
            "objective_atol": 1e-6,
            "objective_rtol": 0.0,
        },
    )

    np.testing.assert_allclose(
        result["sinkhorn"], 0.01, atol=1.1e-6
    )


def test_pipeline_failure_replaces_previous_metric(
    modules, monkeypatch, tmp_path
):
    targets, metrics = modules

    name = "iso_10D"
    target = targets.build_density_class(name)

    output, _ = configure_pipeline(
        modules, monkeypatch, tmp_path, name, target
    )

    parameters = {
        "epsilon": 0.5,
        "max_iterations": 10,
    }

    monkeypatch.setattr(
        metrics,
        "load_json",
        lambda path: {"sinkhorn": parameters},
    )

    calls = []

    def succeed(x, y, **kwargs):
        calls.append(kwargs)
        return 0.25

    monkeypatch.setattr(
        metrics, "sinkhorn_divergence", succeed
    )

    metrics.main()

    path = output / f"eval_metrics_{name}.json"

    first = json.loads(path.read_text())

    assert first["sinkhorn"] == 0.25
    assert calls == [parameters]

    def fail(*args, **kwargs):
        raise SinkhornNumericalError("Budget exhausted")

    monkeypatch.setattr(
        metrics, "sinkhorn_divergence", fail
    )

    metrics.main()

    second = json.loads(path.read_text())

    assert "sinkhorn" not in second

    assert set(second) == set(first) - {"sinkhorn"}

    for key in second:
        np.testing.assert_allclose(second[key], first[key])

    assert not (
        output / f"sinkhorn_diagnostics_{name}.json"
    ).exists()


@pytest.mark.parametrize("invalid", [None, [], 0.1])
def test_invalid_pipeline_configuration(
    modules, monkeypatch, tmp_path, invalid
):
    targets, metrics = modules

    name = "iso_10D"

    output, _ = configure_pipeline(
        modules,
        monkeypatch,
        tmp_path,
        name,
        targets.build_density_class(name),
    )

    monkeypatch.setattr(
        metrics,
        "load_json",
        lambda path: {"sinkhorn": invalid},
    )

    with pytest.raises(ValueError, match="configuration"):
        metrics.main()

    assert not (output / f"eval_metrics_{name}.json").exists()
