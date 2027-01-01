"""Use fixed scores and exact formulas to check prospective evaluation records on CPU."""

import math

import pytest
import torch

from fastgrok import trainer
from fastgrok.config import LossConfig
from fastgrok.metrics import compute_stability_metrics


def test_stablemax_evaluation_separates_reference_loss_and_predictive_loss(monkeypatch):
    """Prieto et al. Eqs. 5–6 give scores (4, 1, 1/2) for the first row."""
    # No model or training step is needed. The last chunk has just one example.
    monkeypatch.setattr(trainer, "predict_logits", lambda model, x, loss_cfg: x)
    logits = torch.tensor([[3., 0., -1.], [0., 0., 0.], [0., 0., 0.]])
    targets = torch.tensor([0, 0, 1])
    metrics = trainer._split_metrics(None, logits, targets, LossConfig(name="stablemax"), "test", 2)
    expected = (math.log(5.5 / 4) + 2 * math.log(3)) / 3
    reference = (math.log1p(math.exp(-3) + math.exp(-4)) + 2 * math.log(3)) / 3
    assert metrics["test_acc"] == pytest.approx(2 / 3)
    assert metrics["test_stablemax_nll_fp64"] == pytest.approx(expected, abs=1e-14)
    assert metrics["test_loss_fp64"] == pytest.approx(reference, abs=1e-14)


def test_training_crossing_cannot_contradict_a_joint_observation():
    """A crossing is allowed between evaluations, but a recorded low score rules it out."""
    history = [
        dict(step=0, train_acc=0.1, test_acc=0.1, train_wall_s=0.),
        dict(step=2, train_acc=0.8, test_acc=0.5, train_wall_s=1.),
    ]
    assert compute_stability_metrics(history, 2, 0, first_train_99_step=1)["t_train_99"] == 1
    with pytest.raises(ValueError, match="crossing conflicts"):
        compute_stability_metrics(history, 2, 0, first_train_99_step=2)
