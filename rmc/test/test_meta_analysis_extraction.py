"""Regression tests for meta-analysis terminal sample extraction."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "meta_analysis"


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.syspath_prepend(str(META))
    return importlib.import_module("run_analysis")


def terminal_cloud():
    return jnp.array(
        [
            [-1.0, 2.0],
            [3.0, -4.0],
            [5.0, 6.0],
        ]
    )


class ClassicalSampler:
    def __init__(self, method, variant):
        self.method = method
        self.variant = variant
        self.calls = 0

        self.terminal = terminal_cloud()
        self.initial = self.terminal - 10.0
        self.proposal = self.terminal + 20.0

        self.qall = [self.initial, self.terminal]

        if variant == "no_path":
            self.qpath = []
        else:
            self.qpath = [
                [self.initial, self.proposal],
                [self.initial, self.proposal],
            ]

        if variant == "zero_mutations":
            mutation_history = []
        else:
            mutation_history = [
                self.initial,
                self.terminal,
            ]

        self.hmc_ = SimpleNamespace(
            qall=mutation_history
        )

        if method == "smc":
            self.logw = jnp.zeros(3)
            self.log_z_estimate = jnp.array(0.0)

    def sample(self):
        self.calls += 1
        return self.terminal


class GenerativeSampler:
    def __init__(self, method):
        self.method = method
        self.calls = 0
        self.train_calls = 0
        self.log_z_estimate = jnp.array(0.0)

        terminal = terminal_cloud()

        self.path = [
            terminal - 10.0,
            terminal - 5.0,
            terminal,
        ]

    def train(self):
        self.train_calls += 1

    def sample(self, *args, **kwargs):
        self.calls += 1

        if self.method == "lfis":
            return (
                self.path,
                jnp.zeros(3),
                jnp.array(0.0),
            )

        if self.method == "pis":
            if kwargs.get("return_log_weights", False):
                return self.path, jnp.zeros(3)
            return self.path, jnp.ones(3)

        if self.method == "dds":
            if kwargs.get("return_log_weights", False):
                return self.path, jnp.zeros(3)
            return self.path

        raise ValueError(self.method)


@pytest.mark.parametrize(
    "method,variant",
    [
        ("hmc", "rejected_proposal"),
        ("hmc", "no_path"),
        ("smc", "positive_mutations"),
        ("smc", "zero_mutations"),
        ("svgd", "ordinary"),
        ("lfis", "ordinary"),
        ("pis", "ordinary"),
        ("dds", "ordinary"),
    ],
)
def test_saved_terminal_ensemble(
    method, variant, pipeline, monkeypatch, tmp_path
):
    target = "test_target"

    path_configs = tmp_path / "configs"
    path_out = tmp_path / "out"

    path_configs.mkdir()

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

    if method in ("hmc", "smc", "svgd"):
        sampler = ClassicalSampler(method, variant)
    else:
        sampler = GenerativeSampler(method)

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

    expected_counts = {
        "density": 7,
        "gradient": 11,
    }

    monkeypatch.setattr(
        pipeline,
        "get_evaluation_counts",
        lambda sampler: expected_counts,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_analysis.py", str(method_config)],
    )

    pipeline.main()

    output = path_out / target

    saved = np.load(
        output / f"samples_{target}.npy"
    )

    counts = json.loads(
        (output / f"counts_{target}.json").read_text()
    )

    assert sampler.calls == 1
    assert counts == expected_counts

    if isinstance(sampler, GenerativeSampler):
        assert sampler.train_calls == 1

    assert saved.shape == (3, 2)

    np.testing.assert_array_equal(
        saved,
        np.asarray(terminal_cloud()),
    )


@pytest.mark.parametrize(
    "target",
    ["iso_10D", "funnel"],
)
def test_hmc_configuration_disables_leapfrog_storage(target):
    config_path = (
        META
        / "hmc"
        / "configs"
        / f"config_{target}.json"
    )

    config = json.loads(config_path.read_text())

    assert config.get("store_path", False) is False


@pytest.mark.parametrize(
    "method,target,numsteps",
    [
        ("hmc", "iso_10D", None),
        ("smc", "funnel", 0),
        ("smc", "funnel", 2),
    ],
)
def test_real_sampler_terminal_ensemble(
    method, target, numsteps, pipeline, monkeypatch, tmp_path
):
    path_configs = tmp_path / "configs"
    path_out = tmp_path / "out"
    path_configs.mkdir()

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

    config = {
        "seed": 2026,
        "nsamples": 8,
        "dim": 10,
        "sample_shape": [8, 10],
        "maxiter": 3,
        "numleapfrog": 2,
        "step_size": 0.01,
        "mean0": 0.1,
        "std0": 0.5,
        "log_freq": 1,
        "store_path": False,
    }

    if method == "smc":
        config.update(
            {
                "T": 3,
                "numsteps": numsteps,
                "ESS_thres": 0.98,
            }
        )

    (path_configs / f"config_{target}.json").write_text(
        json.dumps(config)
    )

    original_constructor = (
        pipeline.construct_sampling_object_and_override_conf
    )

    captured = {}

    def capture_sampler(method, config, density):
        sampler = original_constructor(
            method, config, density
        )

        captured["sampler"] = sampler
        original_sample = sampler.sample

        def capture_sample(*args, **kwargs):
            terminal = original_sample(*args, **kwargs)

            captured["terminal"] = np.asarray(terminal)

            return terminal

        sampler.sample = capture_sample

        return sampler

    monkeypatch.setattr(
        pipeline,
        "construct_sampling_object_and_override_conf",
        capture_sampler,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_analysis.py", str(method_config)],
    )

    pipeline.main()

    output = path_out / target

    saved = np.load(
        output / f"samples_{target}.npy"
    )

    counts = json.loads(
        (output / f"counts_{target}.json").read_text()
    )

    sampler = captured["sampler"]

    assert saved.shape == (8, 10)
    assert np.all(np.isfinite(saved))

    np.testing.assert_array_equal(
        saved, captured["terminal"]
    )

    assert counts == pipeline.get_evaluation_counts(sampler)

    if method == "hmc":
        assert not (output / f"log_weights_{target}.npy").exists()
        assert not (output / f"normalization_{target}.json").exists()
        assert len(sampler.qpath) == 0
        assert len(sampler.qall) == 3

        np.testing.assert_array_equal(
            saved, np.asarray(sampler.q_)
        )

        assert sampler.evaluation_counts == {
            "density": 48,
            "gradient": 80,
        }

    else:
        np.testing.assert_array_equal(
            saved, np.asarray(sampler.hmc_.q_)
        )

        saved_weights = np.load(
            output / f"log_weights_{target}.npy"
        )
        assert saved_weights.shape == (8,)
        np.testing.assert_array_equal(
            saved_weights, np.asarray(sampler.logw)
        )

        normalization = json.loads(
            (output / f"normalization_{target}.json").read_text()
        )
        assert normalization["estimate_type"] == "ratio"
        assert normalization["estimator"] == (
            "sequential_importance_sampling"
        )
        np.testing.assert_allclose(
            normalization["log_z_estimate"],
            sampler.log_z_estimate,
            atol=1e-6,
        )

        assert len(sampler.hmc_.qall) == 3 * numsteps
        assert len(sampler.hmc_.qpath) == 0

        expected_density = 48 * (1 + numsteps)

        expected_gradient = (
            0 if numsteps == 0
            else 24 + 72 * numsteps
        )

        assert sampler.evaluation_counts == {
            "density": expected_density,
            "gradient": expected_gradient,
        }
