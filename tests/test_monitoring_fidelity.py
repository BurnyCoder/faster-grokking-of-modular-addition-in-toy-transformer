"""Regression checks for the registered budget, recorded evidence and diagnostic units."""

import pytest
import torch

from fastgrok import trainer
from fastgrok.config import ExperimentConfig, ModelConfig, OptimizerConfig, TaskConfig, TrainConfig
from fastgrok.data import build_dataset
from fastgrok.metrics import compute_fourier_diagnostics, estimate_step_flops
from fastgrok.pipeline import run_experiment
from scripts import run_stage


@pytest.fixture
def cfg(tmp_path):
    """Use a tiny CPU fixture with a short last minibatch and isolated output paths."""
    return ExperimentConfig(
        run_id="monitor", stage="fixture", task=TaskConfig(modulus=5, batch_size=3),
        model=ModelConfig(d_model=8, num_heads=2, d_mlp=16),
        optimizer=OptimizerConfig(name="adamw", lr=0.001),
        train=TrainConfig(
            device="cpu", search_budget=6, stability_horizon=2, eval_every_early=2,
            save_checkpoint=True, mech_eval_every=0,
            results_dir=str(tmp_path / "results"), checkpoint_dir=str(tmp_path / "checkpoints"),
            log_dir=str(tmp_path / "logs"),
        ),
    )


def test_full_followup_and_short_batches(cfg, monkeypatch):
    """A synthetic held-out success cannot truncate the registered observation period."""
    # First success is at step 4, after a partial epoch: the batches contain 3, 3, 1, 3 pairs.
    calls = 0

    def predictions(model, x, loss_cfg):
        nonlocal calls
        # A test evaluation has 18 rows. Dashboard samples have at most 12.
        if len(x) == 18:
            calls += 1
        label = (x[:, 0] + x[:, 1] + int(calls < 3)) % 5
        return torch.nn.functional.one_hot(label, 5).float()

    monkeypatch.setattr(trainer, "predict_logits", predictions)
    summary = run_experiment(cfg)
    assert summary["stability"]["t_sustained_99"] == 4
    assert summary["steps_executed"] == cfg.train.total_budget
    assert [r["step"] for r in summary["eval_history"]] == [0, 2, 4, 6, 8]
    assert summary["eval_history"][2]["epoch"] == pytest.approx(10 / 7)
    full = estimate_step_flops(cfg.model, 3, 5, 3, cfg.optimizer)
    short = estimate_step_flops(cfg.model, 3, 5, 1, cfg.optimizer)
    assert summary["flops_to_sustained_99"] == 3 * full + short
    # Post-update parameters paired with a stale gradient are not a measured cosine.
    assert summary["final_geometry"]["nlm_grad_weight_cos"] is None


def test_resume_cannot_invent_missing_evaluations(cfg):
    """An observed step in the new cadence must exist in the inherited prefix."""
    part = run_experiment(cfg)
    cfg.train.resume_from = part["checkpoint_path"]
    cfg.run_id = "resumed"
    cfg.train.search_budget += 2
    cfg.train.eval_every_early = 1
    with pytest.raises(ValueError, match="cadence"):
        run_experiment(cfg)


def test_trigger_arms_between_scheduled_observations(cfg, monkeypatch):
    """A brief memorization and subsequent drop can both occur before the next test."""
    cfg.train.eval_every_early = 4
    states = iter([1.0, 0.1, 1.0, 1.0, 1.0, 1.0])
    monkeypatch.setattr(trainer, "_training_accuracy", lambda *args: next(states))
    result = run_experiment(cfg)
    assert result["first_train_99_step"] == 1
    assert [r["step"] for r in result["eval_history"] if r["trigger"] == "train_drop"] == [2]
    assert result["eval_history"][1]["train_acc"] < cfg.train.train_drop_trigger_acc


def test_stage_rejects_reused_identifier_with_different_settings(cfg, monkeypatch):
    """A cached score belongs to the actual treatment, even if an ID was reused."""
    run_experiment(cfg)
    cfg.optimizer.lr *= 2
    monkeypatch.setitem(run_stage.STAGE_REGISTRY, "fixture", lambda url: [cfg])
    with pytest.raises(ValueError, match="configuration"):
        run_stage.run_stage("fixture")


def test_default_training_outputs_cannot_enter_frozen_archive():
    """CLI runs with an old configuration must use a separate results directory."""
    from fastgrok.pipeline import _protect_archive

    original = ExperimentConfig()
    with pytest.raises(ValueError, match="Frozen screening archive"):
        _protect_archive(original)


def test_tiny_nonconstant_power_survives_large_dc_offset():
    """A class-independent DC offset must not erase the nonconstant denominator."""
    p = 5
    data = build_dataset(TaskConfig(modulus=p), torch.device("cpu"))

    class Scores(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.token_embed = torch.nn.Embedding(p + 1, 2)

        def forward(self, x):
            y = (x[:, 0] + x[:, 1]) % p
            return 1e10 + torch.nn.functional.one_hot(y, p).double()

    diag = compute_fourier_diagnostics(Scores(), data)
    assert diag["family_power_share"] == pytest.approx(1.0, abs=1e-8)


def test_table_counts_only_finite_trigger_measurements(cfg):
    """A finite-looking argmax cannot validate a nonfinite loss or the rows after it."""
    from scripts.monitoring_table import monitoring_counts

    record = run_experiment(cfg)
    rows = record["eval_history"]
    rows[0]["trigger"] = "train_drop"
    rows[0]["train_acc"] = 1.0
    rows[1]["test_loss_fp64"] = float("nan")
    rows[2]["trigger"] = "train_drop"
    counts = monitoring_counts(record)
    assert counts["raw_flags"] == 2 and counts["valid_flags"] == counts["recovered"] == 1
    assert counts["missing"] == 0
