"""Regression tests for completed-epoch evaluation scheduling."""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

import rmc.flax.trainer as trainer


class TinyModel(nnx.Module):
    def __init__(self, seed=0):
        self.linear = nnx.Linear(
            1,
            1,
            rngs=nnx.Rngs(seed),
        )

    def __call__(self, x):
        return self.linear(x)


def mse(model, x, y):
    return jnp.mean((model(x) - y) ** 2)


def mse_with_aux(model, x, y):
    loss = mse(model, x, y)
    return loss, 2.0 * loss


def make_dataset():
    x = jnp.array([[-1.0], [0.0], [1.0], [2.0]])
    return {"input": x, "label": 2.0 * x + 1.0}


def adam_step(optimizer):
    return int(
        optimizer.opt_state[1].inner_state[0].count.get_value()
    )


@pytest.mark.parametrize(
    "max_epochs,eval_every,expected_epochs",
    [
        (1, 1, [1]),
        (1, 10, [1]),
        (3, 10, [3]),
        (5, 2, [2, 4, 5]),
        (6, 2, [2, 4, 6]),
        (5, 1, [1, 2, 3, 4, 5]),
    ],
)
@pytest.mark.parametrize("has_aux", [False, True])
def test_completed_epoch_evaluation(
    max_epochs,
    eval_every,
    expected_epochs,
    has_aux,
    monkeypatch,
    capsys,
):
    config = {
        "opt_type": "ADAM",
        "base_lr": 1.0e-3,
        "batch_size": 2,
        "max_epochs": max_epochs,
        "eval_every": eval_every,
        "max_loss": -1.0,
        "has_aux": has_aux,
        "criterion": mse_with_aux if has_aux else mse,
    }

    model = TinyModel(seed=0)
    ds = make_dataset()

    batch_counts = []
    evaluation_epochs = []

    original_eval_step = trainer.eval_step

    def counted_eval_step(*args, **kwargs):
        evaluation_epochs.append(len(batch_counts) // 2)
        return original_eval_step(*args, **kwargs)

    monkeypatch.setattr(
        trainer,
        "eval_step",
        counted_eval_step,
    )

    result = trainer.train(
        config,
        model,
        jax.random.PRNGKey(2026),
        ds,
        test_ds=ds,
        return_optimizer=True,
        evaluation_callback=batch_counts.append,
    )

    expected_steps = 2 * max_epochs

    assert result[0] is model
    assert adam_step(result[-1]) == expected_steps
    assert batch_counts == [2] * expected_steps

    # Two test minibatches per scheduled evaluation.
    expected_calls = [
        epoch
        for epoch in expected_epochs
        for _ in range(2)
    ]

    assert evaluation_epochs == expected_calls

    output = capsys.readouterr().out

    reported_epochs = [
        int(epoch)
        for epoch in re.findall(r"Epoch:\s*(\d+)", output)
    ]

    assert reported_epochs == expected_epochs

    if has_aux:
        assert len(result) == 4
        loss, aux_loss = result[1:3]

        assert np.isfinite(float(loss))
        assert np.isfinite(float(aux_loss))

        np.testing.assert_allclose(
            aux_loss,
            2.0 * loss,
            rtol=1e-5,
            atol=1e-6,
        )
    else:
        assert len(result) == 3
        assert np.isfinite(float(result[1]))
