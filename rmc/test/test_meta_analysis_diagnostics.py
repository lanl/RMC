"""Regression tests for meta-analysis sampling diagnostics."""

import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmc.metrics.evaluation_counts import get_evaluation_counts
from rmc.test.test_dds_log_z import make_sampler as make_dds
from rmc.test.test_meta_analysis_extraction import (
    pipeline,
    terminal_cloud,
)


WEIGHTED_METHODS = ("smc", "lfis", "pis", "dds")
UNWEIGHTED_METHODS = ("hmc", "svgd")

WEIGHT_VALUES = np.array(
    [-4.0, 1.5, -0.25],
    dtype=np.float32,
)

NORMALIZATION_METADATA = {
    "smc": ("ratio", "sequential_importance_sampling"),
    "lfis": ("ratio", "thermodynamic_integration"),
    "pis": ("absolute", "path_importance_sampling"),
    "dds": ("absolute", "path_importance_sampling"),
}


class DiagnosticSampler:
    def __init__(
        self,
        method,
        log_weights=None,
        log_z_estimate=None,
    ):
        self.method = method
        self.calls = 0
        self.weighted_requested = False

        self.terminal = terminal_cloud()
        self.path = [
            self.terminal - 2.0,
            self.terminal - 1.0,
            self.terminal,
        ]

        self.logw = jnp.asarray(
            WEIGHT_VALUES if log_weights is None else log_weights
        )

        if log_z_estimate is None:
            if method == "smc":
                log_z_estimate = 3.7
            elif method == "lfis":
                log_z_estimate = -2.4
            else:
                log_z_estimate = (
                    jax.scipy.special.logsumexp(self.logw)
                    - jnp.log(self.logw.shape[0])
                )

        self.log_z_estimate = jnp.asarray(log_z_estimate)

        self.evaluation_counts = {
            "density": 7,
            "gradient": 11,
        }

    def sample(self, *args, **kwargs):
        self.calls += 1

        if self.method in ("hmc", "smc", "svgd"):
            return self.terminal

        if self.method == "lfis":
            self.weighted_requested = bool(args[1])

            return (
                self.path,
                self.logw,
                self.log_z_estimate,
            )

        self.weighted_requested = kwargs.get(
            "return_log_weights", False
        )

        if self.method == "pis":
            if self.weighted_requested:
                return self.path, self.logw

            return self.path, jnp.exp(self.logw)

        if self.method == "dds":
            if self.weighted_requested:
                self.evaluation_counts["density"] += len(
                    self.terminal
                )

                return self.path, self.logw

            return self.path

        raise ValueError(self.method)


def configure_run(
    pipeline,
    monkeypatch,
    tmp_path,
    method,
    sampler,
):
    target = "test_target"

    path_configs = tmp_path / "configs"
    path_out = tmp_path / "out"

    path_configs.mkdir(exist_ok=True)

    method_config = tmp_path / "config.json"

    method_config.write_text(
        json.dumps(
            {
                "targets": [target],
                "method": method,
                "path_configs": str(path_configs),
                "path_out": str(path_out),
            }
        )
    )

    (path_configs / f"config_{target}.json").write_text(
        json.dumps(
            {
                "seed": 2026,
                "nsamples": 3,
                "dim": 2,
                "sample_shape": [3, 2],
            }
        )
    )

    monkeypatch.setattr(
        pipeline,
        "build_density_class",
        lambda name: object(),
    )

    monkeypatch.setattr(
        pipeline,
        "construct_sampling_object_and_override_conf",
        lambda method, config, density: sampler,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_analysis.py", str(method_config)],
    )

    return path_out / target


def read_normalization(output):
    return json.loads(
        (output / "normalization_test_target.json").read_text()
    )


def assert_diagnostics(
    output,
    method,
    expected_weights,
    expected_log_z,
):
    weights = np.load(
        output / "log_weights_test_target.npy"
    )

    assert weights.shape == (3,)

    np.testing.assert_array_equal(
        weights, np.asarray(expected_weights)
    )

    metadata = read_normalization(output)

    expected_type, expected_estimator = NORMALIZATION_METADATA[
        method
    ]

    assert metadata["estimate_type"] == expected_type
    assert metadata["estimator"] == expected_estimator

    np.testing.assert_allclose(
        metadata["log_z_estimate"],
        expected_log_z,
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.parametrize("method", WEIGHTED_METHODS)
def test_weighted_sampler_persistence(
    method, pipeline, monkeypatch, tmp_path
):
    sampler = DiagnosticSampler(method)

    output = configure_run(
        pipeline, monkeypatch, tmp_path, method, sampler
    )

    pipeline.main()

    assert sampler.calls == 1

    if method != "smc":
        assert sampler.weighted_requested

    np.testing.assert_array_equal(
        np.load(output / "samples_test_target.npy"),
        sampler.terminal,
    )

    assert_diagnostics(
        output,
        method,
        sampler.logw,
        sampler.log_z_estimate,
    )

    counts = json.loads(
        (output / "counts_test_target.json").read_text()
    )

    assert counts == get_evaluation_counts(sampler)

    expected_density = 10 if method == "dds" else 7

    assert counts["sampling"]["density"] == expected_density


@pytest.mark.parametrize("method", UNWEIGHTED_METHODS)
def test_unweighted_sampler_has_no_diagnostics(
    method, pipeline, monkeypatch, tmp_path
):
    sampler = DiagnosticSampler(method)

    output = configure_run(
        pipeline, monkeypatch, tmp_path, method, sampler
    )

    pipeline.main()

    assert (output / "samples_test_target.npy").is_file()
    assert (output / "counts_test_target.json").is_file()

    assert not (output / "log_weights_test_target.npy").exists()
    assert not (output / "normalization_test_target.json").exists()


@pytest.mark.parametrize(
    "log_weights",
    [
        np.array([1.0, 2.0]),
        np.array([[1.0], [2.0], [3.0]]),
        np.array([np.nan, 1.0, 2.0]),
        np.array([np.inf, 1.0, 2.0]),
        np.array([-np.inf, -np.inf, -np.inf]),
        np.array([]),
    ],
    ids=[
        "wrong_length",
        "wrong_rank",
        "nan",
        "positive_infinity",
        "zero_total_mass",
        "empty",
    ],
)
def test_invalid_weights_rejected(
    log_weights, pipeline, monkeypatch, tmp_path
):
    sampler = DiagnosticSampler(
        "smc",
        log_weights=log_weights,
        log_z_estimate=0.4,
    )

    output = configure_run(
        pipeline, monkeypatch, tmp_path, "smc", sampler
    )

    with pytest.raises(ValueError):
        pipeline.main()

    assert not (output / "samples_test_target.npy").exists()
    assert not (output / "counts_test_target.json").exists()
    assert not (output / "log_weights_test_target.npy").exists()
    assert not (output / "normalization_test_target.json").exists()


@pytest.mark.parametrize(
    "log_z_estimate",
    [
        np.nan,
        np.inf,
        -np.inf,
        np.array([0.1, 0.2]),
    ],
    ids=[
        "nan",
        "positive_infinity",
        "negative_infinity",
        "nonscalar",
    ],
)
def test_invalid_normalization_rejected(
    log_z_estimate, pipeline, monkeypatch, tmp_path
):
    sampler = DiagnosticSampler(
        "smc",
        log_z_estimate=log_z_estimate,
    )

    output = configure_run(
        pipeline, monkeypatch, tmp_path, "smc", sampler
    )

    with pytest.raises(ValueError):
        pipeline.main()

    assert not (output / "samples_test_target.npy").exists()
    assert not (output / "counts_test_target.json").exists()
    assert not (output / "log_weights_test_target.npy").exists()
    assert not (output / "normalization_test_target.json").exists()


@pytest.mark.parametrize("method", UNWEIGHTED_METHODS)
def test_stale_diagnostics_removed(
    method, pipeline, monkeypatch, tmp_path
):
    sampler = DiagnosticSampler(method)

    output = configure_run(
        pipeline, monkeypatch, tmp_path, method, sampler
    )

    output.mkdir(parents=True)

    weights_path = output / "log_weights_test_target.npy"
    normalization_path = output / "normalization_test_target.json"

    np.save(weights_path, WEIGHT_VALUES)

    normalization_path.write_text(
        json.dumps({"log_z_estimate": 10.0})
    )

    pipeline.main()

    assert (output / "samples_test_target.npy").is_file()
    assert (output / "counts_test_target.json").is_file()

    assert not weights_path.exists()
    assert not normalization_path.exists()


def test_zero_weight_particle_preserved(
    pipeline, monkeypatch, tmp_path
):
    sampler = DiagnosticSampler(
        "smc",
        log_weights=[-np.inf, 1.5, -0.25],
        log_z_estimate=0.4,
    )

    output = configure_run(
        pipeline, monkeypatch, tmp_path, "smc", sampler
    )

    pipeline.main()

    assert_diagnostics(
        output,
        "smc",
        sampler.logw,
        sampler.log_z_estimate,
    )


@pytest.mark.parametrize("parameterization", ["f", "u"])
def test_real_dds_diagnostics(
    parameterization, pipeline, monkeypatch, tmp_path
):
    sampler = make_dds(
        parameterization,
        constant=0.4,
        control=(0.2, -0.1),
    )

    reference_sampler = make_dds(
        parameterization,
        constant=0.4,
        control=(0.2, -0.1),
    )

    key = jax.random.PRNGKey(2026)
    _, subkey = jax.random.split(key)

    expected_paths, expected_log_weights = (
        reference_sampler.sample(
            3, subkey, return_log_weights=True
        )
    )

    # The fixture represents an already-trained control.
    monkeypatch.setattr(
        type(sampler),
        "train",
        lambda self: None,
    )

    output = configure_run(
        pipeline, monkeypatch, tmp_path, "dds", sampler
    )

    pipeline.main()

    np.testing.assert_array_equal(
        np.load(output / "samples_test_target.npy"),
        expected_paths[-1],
    )

    assert_diagnostics(
        output,
        "dds",
        expected_log_weights,
        reference_sampler.log_z_estimate,
    )

    counts = json.loads(
        (output / "counts_test_target.json").read_text()
    )

    assert counts == get_evaluation_counts(sampler)
    assert counts["sampling"]["density"] == 3
    assert counts["sampling"]["gradient"] == 0
    assert counts["sampling"]["hvp"] == 0


@pytest.mark.parametrize(
    "constant,control",
    [(0.4, "state_dependent"), (1000.0, "zero")],
)
def test_real_pis_diagnostics(
    constant, control, pipeline, monkeypatch, tmp_path
):
    from rmc.test.test_log_z_api import make_pis
    from rmc.test.test_pis_importance_weights import reference_log_weights

    sampler, _ = make_pis(constant, control)
    reference_sampler, _ = make_pis(constant, control)

    _, subkey = jax.random.split(jax.random.PRNGKey(2026))

    paths, weights = reference_sampler.sample(
        3, subkey, return_log_weights=True
    )

    np.testing.assert_allclose(
        weights,
        reference_log_weights(reference_sampler, paths),
        rtol=1e-5,
        atol=1e-4,
    )

    monkeypatch.setattr(type(sampler), "train", lambda self: None)

    output = configure_run(
        pipeline, monkeypatch, tmp_path, "pis", sampler
    )

    pipeline.main()

    np.testing.assert_array_equal(
        np.load(output / "samples_test_target.npy"),
        paths[-1],
    )

    assert_diagnostics(
        output, "pis", weights,
        reference_sampler.log_z_estimate,
    )

    assert np.all(np.isfinite(
        np.load(output / "log_weights_test_target.npy")
    ))

    counts = json.loads(
        (output / "counts_test_target.json").read_text()
    )

    assert counts == get_evaluation_counts(sampler)
    assert counts["sampling"]["density"] == 3
    assert counts["sampling"]["gradient"] == 0


def test_real_lfis_diagnostics(
    pipeline, monkeypatch, tmp_path
):
    from rmc.test.test_log_z_api import make_lfis

    sampler, _ = make_lfis(monkeypatch, constant=0.4)
    reference_sampler, _ = make_lfis(monkeypatch, constant=0.4)

    _, subkey = jax.random.split(jax.random.PRNGKey(2026))

    paths, weights, log_z = reference_sampler.sample(
        3, True, subkey
    )

    monkeypatch.setattr(type(sampler), "train", lambda self: None)

    output = configure_run(
        pipeline, monkeypatch, tmp_path, "lfis", sampler
    )

    pipeline.main()

    np.testing.assert_array_equal(
        np.load(output / "samples_test_target.npy"),
        paths[-1],
    )

    assert_diagnostics(output, "lfis", weights, log_z)

    np.testing.assert_allclose(log_z, 0.4, atol=1e-5)

    counts = json.loads(
        (output / "counts_test_target.json").read_text()
    )

    assert counts == get_evaluation_counts(sampler)
    assert counts["sampling"]["density"] == 6
    assert counts["sampling"]["gradient"] == 6
