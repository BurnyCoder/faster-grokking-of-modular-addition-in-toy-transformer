"""End-to-end pipeline, checkpoint, and live dashboard smoke tests."""

from pathlib import Path

import torch
from fastapi.testclient import TestClient

from fastgrok.config import (
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimizerConfig,
    TaskConfig,
    TrainConfig,
)
from fastgrok.dashboard_server import create_app
from fastgrok.pipeline import run_experiment


def test_end_to_end_pipeline_and_dashboard_inference(tmp_path: Path):
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ExperimentConfig(
        run_id="smoke_go_muon",
        stage="smoke",
        track="1A",
        method_label="Go-MUON (PolarExp) + RowClip",
        task=TaskConfig(name="mod_add_nanda", modulus=23, train_fraction=0.5, split_seed=101),
        model=ModelConfig(name="nanda_1l", d_model=32, num_heads=4, num_layers=1, d_mlp=64),
        loss=LossConfig(name="log1p_ce"),
        optimizer=OptimizerConfig(
            name="go_muon",
            lr=0.05,
            aux_lr=3e-3,
            momentum=0.8,
            kfac_refresh_k=4,
            polar_method="polar_express",
            polar_steps=5,
            row_clip_max_norm=2.0,
            warmup_steps=5,
        ),
        train=TrainConfig(
            seed=101,
            search_budget=25,
            stability_horizon=15,
            eval_every_early=10,
            mech_eval_every=20,
            device=device_str,
            save_checkpoint=True,
            log_dir=str(tmp_path / "logs"),
            results_dir=str(tmp_path / "results"),
            checkpoint_dir=str(tmp_path / "checkpoints"),
        ),
    )

    summary = run_experiment(cfg)
    assert Path(summary["log_path"]).exists()
    assert Path(summary["result_path"]).exists()
    assert Path(summary["checkpoint_path"]).exists()
    assert summary["steps_executed"] == 40
    assert summary["final_fourier"]["applicable"] is True
    assert len(summary["sample_predictions"]) == 12
    assert summary["stability"]["final_train_acc"] > 0.2

    # Verify FastAPI live dashboard event ingestion and interactive checkpoint inference with logs.
    client = TestClient(create_app())
    r_ev = client.post("/api/event", json={"type": "eval", "run_id": "smoke_go_muon", "metrics": {"step": 1}})
    assert r_ev.status_code == 200
    r_inf = client.post("/api/infer", json={"checkpoint_path": summary["checkpoint_path"], "a": 7, "b": 11})
    assert r_inf.status_code == 200
    body = r_inf.json()
    assert body["ok"] is True
    assert body["ground_truth"] == (7 + 11) % 23
    assert any("Weights loaded successfully" in line for line in body["logs"])
