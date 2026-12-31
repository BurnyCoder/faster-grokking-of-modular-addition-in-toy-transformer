"""Numerical failures must remain auditable without creating spurious scores."""

import json
import math
import sys
from pathlib import Path

import pytest
import torch

from fastgrok import trainer
from fastgrok.config import ExperimentConfig, ModelConfig, OptimizerConfig, TaskConfig, TrainConfig
from fastgrok.pipeline import run_experiment
from scripts import run_experiment as single_cli, run_stage as stage_cli


@pytest.fixture
def cfg(tmp_path):
    """Keep the synthetic problem and all outputs separate from historical data."""
    return ExperimentConfig(
        run_id="synthetic", stage="stageX", task=TaskConfig(modulus=7),
        model=ModelConfig(d_model=8, num_heads=2, d_mlp=16),
        optimizer=OptimizerConfig(name="adamw", lr=0.001),
        train=TrainConfig(
            device="cpu", search_budget=1, stability_horizon=1, eval_every_early=1,
            save_checkpoint=True, mech_eval_every=0,
            results_dir=str(tmp_path / "results"), checkpoint_dir=str(tmp_path / "weights"),
            log_dir=str(tmp_path / "logs"),
        ),
    )


def assert_failure(cfg, summary, step):
    """Verify strict JSON, physical isolation, finite history and a useful log."""
    root = Path(cfg.train.results_dir)
    path = Path(summary["failure_path"])
    assert path.parent == root / "failed_attempts" / cfg.stage
    on_disk = json.loads(path.read_text(encoding="utf-8"), parse_constant=pytest.fail)
    assert on_disk == summary
    assert summary["status"] == "numerical_failure" and summary["failed_step"] == step
    assert "stability" not in summary and "sample_predictions" not in summary
    assert "numerical_failure" in Path(summary["log_path"]).read_text(encoding="utf-8")
    assert not (root / cfg.stage / f"{cfg.run_id}.json").exists()
    assert not Path(cfg.train.checkpoint_dir).exists()


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_invalid_training_loss_stops_before_update_and_preserves_attempts(cfg, monkeypatch, bad):
    """An off-cadence loss can fail even when the previous evaluation was valid."""
    cfg.train.eval_every_early = 10
    monkeypatch.setattr(trainer, "compute_loss", lambda *args, **kw: torch.tensor(bad))
    monkeypatch.setattr(trainer.CompositeOptimizer, "step", lambda self: pytest.fail("invalid update"))
    first = run_experiment(cfg)
    second = run_experiment(cfg)
    for summary in (first, second):
        assert_failure(cfg, summary, 1)
        assert [x["step"] for x in summary["eval_history"]] == [0]
        assert "training loss" in summary["reason"]
    assert first["failure_path"] != second["failure_path"]


def test_invalid_test_loss_is_not_a_valid_accuracy_observation(cfg, monkeypatch):
    """Recreate a finite argmax with a nonfinite loss at the second test evaluation."""
    original = trainer.float64_cross_entropy
    calls = 0

    def injected(logits, labels):
        nonlocal calls
        calls += 1
        return torch.tensor(math.nan) if calls == 4 else original(logits, labels)

    monkeypatch.setattr(trainer, "float64_cross_entropy", injected)
    events = []
    monkeypatch.setattr(trainer, "_post_telemetry", lambda url, payload: events.append(payload))
    summary = run_experiment(cfg)
    assert_failure(cfg, summary, 1)
    assert "test loss" in summary["reason"]
    assert [x["step"] for x in summary["eval_history"]] == [0]
    assert [e["metrics"]["step"] for e in events if e["type"] == "eval"] == [0]


def test_invalid_logits_are_never_scored(cfg, monkeypatch):
    """Argmax always returns an integer, even if all scores are undefined."""
    monkeypatch.setattr(trainer, "predict_logits", lambda model, x, **kw: torch.full((len(x), 7), math.nan))
    summary = run_experiment(cfg)
    assert_failure(cfg, summary, 0)
    assert not summary["eval_history"]
    assert "logits" in summary["reason"]


def test_nonfinite_diagnostic_cannot_escape_in_final_json_or_checkpoint(cfg, monkeypatch):
    monkeypatch.setattr(trainer, "compute_fourier_diagnostics", lambda *a, **k: {"power": [math.inf]})
    summary = run_experiment(cfg)
    assert_failure(cfg, summary, 2)


def test_cli_marks_failures_and_stage_continues(cfg, monkeypatch, tmp_path, capsys):
    """A failed setting must neither look complete nor hide later attempts."""
    config_path = tmp_path / "config.json"
    config_path.write_text(cfg.to_json(), encoding="utf-8")
    failed = {"run_id": cfg.run_id, "status": "numerical_failure", "failed_step": 8,
              "reason": "training loss", "failure_path": "attempt.json"}
    monkeypatch.setattr(single_cli, "run_experiment", lambda cfg: failed)
    monkeypatch.setattr(sys, "argv", ["run_experiment", "--config", str(config_path)])
    with pytest.raises(SystemExit) as exc:
        single_cli.main()
    assert exc.value.code != 0

    attempted = []
    monkeypatch.setitem(stage_cli.STAGE_REGISTRY, "synthetic", lambda url: [cfg, cfg])
    monkeypatch.setattr(stage_cli, "run_experiment", lambda cfg: attempted.append(cfg.run_id) or failed)
    monkeypatch.setattr(sys, "argv", ["run_stage", "--stage", "synthetic"])
    with pytest.raises(SystemExit) as exc:
        stage_cli.main()
    assert exc.value.code != 0
    assert len(attempted) == 2
    out = capsys.readouterr().out
    assert "attempt.json" in out and "DONE" not in out


def test_legacy_invalid_loss_remains_readable_without_republishing_scores(cfg, monkeypatch):
    """Use a synthetic legacy record so no historical file is changed."""
    path = Path(cfg.train.results_dir) / cfg.stage / f"{cfg.run_id}.json"
    path.parent.mkdir(parents=True)
    raw = '{"eval_history":[{"step":960,"train_loss_fp64":NaN,"test_loss_fp64":NaN,"test_acc":1}]}'
    path.write_text(raw, encoding="utf-8")
    monkeypatch.setitem(stage_cli.STAGE_REGISTRY, "legacy", lambda url: [cfg])
    monkeypatch.setattr(stage_cli, "run_experiment", lambda cfg: pytest.fail("unexpected retraining"))
    (summary,) = stage_cli.run_stage("legacy")
    assert summary["status"] == "numerical_failure" and summary["failed_step"] == 960
    assert "stability" not in summary and not summary["eval_history"]
    assert path.read_text(encoding="utf-8") == raw
