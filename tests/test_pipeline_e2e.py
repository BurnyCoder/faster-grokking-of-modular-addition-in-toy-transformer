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
    client = TestClient(create_app(checkpoint_root=tmp_path / "checkpoints"))
    r_ev = client.post("/api/event", json={"type": "eval", "run_id": "smoke_go_muon", "metrics": {"step": 1}})
    assert r_ev.status_code == 200
    r_inf = client.post("/api/infer", json={"checkpoint_path": summary["checkpoint_path"], "a": 7, "b": 11})
    assert r_inf.status_code == 200
    body = r_inf.json()
    assert body["ok"] is True
    assert body["ground_truth"] == (7 + 11) % 23
    assert any("Weights loaded successfully" in line for line in body["logs"])

    # R10 (C10-security): Verify path traversal, outside paths, .opt.pt, and UNC paths are blocked (403).
    for bad_path in (
        "../results/smoke_go_muon.json",
        str(tmp_path / "outside.pt"),
        summary["checkpoint_path"].replace(".pt", ".opt.pt"),
        r"\\evil-host\share\payload.pt",
    ):
        r_bad = client.post("/api/infer", json={"checkpoint_path": bad_path, "a": 1, "b": 2})
        assert r_bad.status_code == 403, f"Expected 403 for {bad_path}, got {r_bad.status_code}"


def test_review2_checkpoint_resume_parity(tmp_path: Path):
    # R9 (C10-resume): Interrupted + resumed runs must match uninterrupted runs across
    # Go-MUON (step_count + K-FAC), AngularMuown (step_count), and Grokfast-EMA (_grokfast_state).
    for opt_name in ("go_muon", "angular_muown", "grokfast_ema"):
        base_kwargs = dict(
            stage="resume_test",
            track="1A",
            task=TaskConfig(name="mod_add_nanda", modulus=17, train_fraction=0.5, split_seed=101),
            model=ModelConfig(name="nanda_1l", d_model=16, num_heads=2, num_layers=1, d_mlp=32),
            loss=LossConfig(name="log1p_ce"),
            optimizer=OptimizerConfig(
                name=opt_name,  # type: ignore[arg-type]
                lr=0.02 if opt_name != "grokfast_ema" else 1e-3,
                aux_lr=1e-3,
                kfac_refresh_k=3,
                warmup_steps=5,
            ),
        )
        # Uninterrupted 0..20 run.
        cfg_full = ExperimentConfig(
            run_id=f"full_{opt_name}",
            **base_kwargs,
            train=TrainConfig(
                seed=101,
                search_budget=10,
                stability_horizon=10,
                eval_every_early=10,
                mech_eval_every=100,
                device="cpu",
                save_checkpoint=False,
                log_dir=str(tmp_path / "logs"),
                results_dir=str(tmp_path / "results"),
                checkpoint_dir=str(tmp_path / "checkpoints"),
            ),
        )
        res_full = run_experiment(cfg_full)

        # Part 1: 0..10 with checkpoint.
        cfg_p1 = ExperimentConfig(
            run_id=f"p1_{opt_name}",
            **base_kwargs,
            train=TrainConfig(
                seed=101,
                search_budget=5,
                stability_horizon=5,
                eval_every_early=5,
                mech_eval_every=100,
                device="cpu",
                save_checkpoint=True,
                log_dir=str(tmp_path / "logs"),
                results_dir=str(tmp_path / "results"),
                checkpoint_dir=str(tmp_path / "checkpoints"),
            ),
        )
        res_p1 = run_experiment(cfg_p1)

        # Part 2: resume from step 10 -> 20 (also verify Go-MUON B_bar remains float64, Review #3 M1!).
        if opt_name == "go_muon":
            from fastgrok.models import build_model
            from fastgrok.optimizers import build_optimizer

            m_chk = build_model(base_kwargs["model"], 18, 17, 3, torch.device("cpu"))
            co_chk = build_optimizer(m_chk, base_kwargs["optimizer"])
            opt_sd = torch.load(Path(res_p1["checkpoint_path"]).with_suffix(".opt.pt"), weights_only=False)
            co_chk.load_state_dict(opt_sd)
            assert co_chk.go_muon is not None
            for p_m in co_chk.go_muon.param_groups[0]["params"]:
                b_bar = co_chk.go_muon.state[p_m]["B_bar"]
                assert b_bar is not None and b_bar.dtype == torch.float64, "Go-MUON B_bar truncated to float32!"
            co_chk.cleanup()

        cfg_p2 = ExperimentConfig(
            run_id=f"p2_{opt_name}",
            **base_kwargs,
            train=TrainConfig(
                seed=101,
                search_budget=10,
                stability_horizon=10,
                eval_every_early=10,
                mech_eval_every=100,
                device="cpu",
                save_checkpoint=False,
                resume_from=res_p1["checkpoint_path"],
                log_dir=str(tmp_path / "logs"),
                results_dir=str(tmp_path / "results"),
                checkpoint_dir=str(tmp_path / "checkpoints"),
            ),
        )
        res_p2 = run_experiment(cfg_p2)
        assert res_p2["steps_executed"] == 20
        loss_full = res_full["eval_history"][-1]["train_loss_fp64"]
        loss_res = res_p2["eval_history"][-1]["train_loss_fp64"]
        assert abs(loss_full - loss_res) < 1e-6, f"Resume mismatch for {opt_name}: {loss_full} vs {loss_res}"


def test_review2_cudagraph_end_to_end_parity(tmp_path: Path):
    # R8 (C6): CUDAGraph execution mode must actually capture & match gpu_resident numerically on CUDA.
    if not torch.cuda.is_available():
        return
    common = dict(
        stage="cg_test",
        track="1A",
        task=TaskConfig(name="mod_add_nanda", modulus=23, train_fraction=0.5, split_seed=101),
        model=ModelConfig(name="nanda_1l", d_model=32, num_heads=4, num_layers=1, d_mlp=64),
        loss=LossConfig(name="log1p_ce"),
        optimizer=OptimizerConfig(name="adamw", lr=3e-3, weight_decay=0.5, warmup_steps=0),
    )
    res_eager = run_experiment(
        ExperimentConfig(
            run_id="cg_ref",
            **common,
            train=TrainConfig(
                seed=101,
                search_budget=15,
                stability_horizon=15,
                eval_every_early=10,
                mech_eval_every=100,
                execution_mode="gpu_resident",
                device="cuda",
                save_checkpoint=False,
                log_dir=str(tmp_path / "logs"),
                results_dir=str(tmp_path / "results"),
                checkpoint_dir=str(tmp_path / "checkpoints"),
            ),
        )
    )
    res_cg = run_experiment(
        ExperimentConfig(
            run_id="cg_graph",
            **common,
            train=TrainConfig(
                seed=101,
                search_budget=15,
                stability_horizon=15,
                eval_every_early=10,
                mech_eval_every=100,
                execution_mode="cudagraph",
                device="cuda",
                save_checkpoint=False,
                log_dir=str(tmp_path / "logs"),
                results_dir=str(tmp_path / "results"),
                checkpoint_dir=str(tmp_path / "checkpoints"),
            ),
        )
    )
    assert res_cg["effective_execution_mode"] == "cudagraph"
    assert abs(res_cg["eval_history"][-1]["train_loss_fp64"] - res_eager["eval_history"][-1]["train_loss_fp64"]) < 1e-4
    assert abs(res_cg["eval_history"][-1]["test_loss_fp64"] - res_eager["eval_history"][-1]["test_loss_fp64"]) < 1e-4
