"""Campaign v2 infrastructure tests: provenance hashes, unordered splits, clocks, atomic crash-recovery."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fastgrok.config import (
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimizerConfig,
    TaskConfig,
    TrainConfig,
)
from fastgrok.data import build_dataset
from fastgrok.pipeline import run_experiment


def test_v2_unordered_split_has_zero_reversed_pair_leakage():
    """Grouping {(a, b), (b, a)} wholly into train or test eliminates reversed-pair overlap."""
    ds = build_dataset(
        TaskConfig(name="mod_add_nanda", modulus=23, train_fraction=0.30, split_seed=101, split_mode="unordered"),
        device=torch.device("cpu"),
    )
    train_pairs = {(int(r[0]), int(r[1])) for r in ds.train_inputs}
    test_pairs = {(int(r[0]), int(r[1])) for r in ds.test_inputs}
    assert train_pairs.isdisjoint(test_pairs)
    for a, b in test_pairs:
        assert (b, a) not in train_pairs, f"Reversed pair ({b}, {a}) leaked into training!"
    assert ds.test_no_rev_mask is not None
    # Every off-diagonal test pair in an unordered split must have test_no_rev_mask == True.
    off_diag = ds.test_inputs[:, 0] != ds.test_inputs[:, 1]
    assert torch.equal(ds.test_no_rev_mask, off_diag)
    assert len(ds.split_indices_sha256) == 64


def test_v2_unordered_split_rejected_for_non_commutative_tasks():
    with pytest.raises(ValueError, match="split_mode='unordered'"):
        build_dataset(
            TaskConfig(name="mod_div_power", modulus=17, train_fraction=0.5, split_seed=101, split_mode="unordered"),
            device=torch.device("cpu"),
        )


def test_v2_provenance_hashes_and_separated_clocks(tmp_path: Path):
    """Paired arms on the same seed must certify identical init_weight_sha256 & split_indices_sha256."""
    common = dict(
        stage="v2_prov",
        track="1A",
        task=TaskConfig(name="mod_add_nanda", modulus=17, train_fraction=0.5, split_seed=101),
        model=ModelConfig(name="nanda_1l", d_model=16, num_heads=2, num_layers=1, d_mlp=32),
        loss=LossConfig(name="log1p_ce"),
    )
    r_adam = run_experiment(
        ExperimentConfig(
            run_id="prov_adamw",
            **common,
            optimizer=OptimizerConfig(name="adamw", lr=3e-3, weight_decay=0.5),
            train=TrainConfig(
                seed=101, search_budget=10, stability_horizon=10, eval_every_early=10, mech_eval_every=10,
                device="cpu", log_dir=str(tmp_path / "logs"), results_dir=str(tmp_path / "results"),
                checkpoint_dir=str(tmp_path / "ckpts"),
            ),
        )
    )
    r_muon = run_experiment(
        ExperimentConfig(
            run_id="prov_muon",
            **common,
            optimizer=OptimizerConfig(name="muon", lr=0.05, aux_lr=1e-3, weight_decay=0.1),
            train=TrainConfig(
                seed=101, search_budget=10, stability_horizon=10, eval_every_early=10, mech_eval_every=10,
                device="cpu", log_dir=str(tmp_path / "logs"), results_dir=str(tmp_path / "results"),
                checkpoint_dir=str(tmp_path / "ckpts"),
            ),
        )
    )
    r_other_seed = run_experiment(
        ExperimentConfig(
            run_id="prov_seed102",
            **common,
            optimizer=OptimizerConfig(name="adamw", lr=3e-3, weight_decay=0.5),
            train=TrainConfig(
                seed=102, search_budget=10, stability_horizon=10, eval_every_early=10, mech_eval_every=10,
                device="cpu", log_dir=str(tmp_path / "logs"), results_dir=str(tmp_path / "results"),
                checkpoint_dir=str(tmp_path / "ckpts"),
            ),
        )
    )
    assert r_adam["provenance"]["init_weight_sha256"] == r_muon["provenance"]["init_weight_sha256"]
    assert r_adam["provenance"]["split_indices_sha256"] == r_muon["provenance"]["split_indices_sha256"]
    assert r_adam["provenance"]["init_weight_sha256"] != r_other_seed["provenance"]["init_weight_sha256"]
    # Separated clocks & reversal-free accuracy present and valid.
    assert r_adam["total_train_wall_s"] >= 0.0
    assert r_adam["total_eval_wall_s"] >= 0.0
    assert r_adam["total_mech_wall_s"] >= 0.0
    assert r_adam["total_end_to_end_wall_s"] >= r_adam["total_train_wall_s"]
    assert "test_acc_no_rev" in r_adam["eval_history"][0]
    assert "end_to_end_wall_s" in r_adam["eval_history"][0]
    assert "actual_loss_zero_sum_max_err" in r_adam["mech_history"][0]
    assert r_adam["mech_history"][0]["post_weights_step"] == 10
    assert r_adam["mech_history"][0]["nlm_weights_step"] == 9


@pytest.mark.parametrize("opt_name", ["go_muon", "angular_muown", "grokfast_ema"])
def test_v2_periodic_atomic_resume_exact_parity_cpu(tmp_path: Path, opt_name: str):
    """Simulated crash mid-run followed by resuming from atomic .resume.pt matches uninterrupted training."""
    base_kwargs = dict(
        stage="v2_atomic",
        track="1A",
        task=TaskConfig(name="mod_add_power", modulus=13, train_fraction=0.5, split_seed=101, batch_size=32),
        model=ModelConfig(
            name="power_2l", d_model=16, num_heads=2, num_layers=1, d_mlp=32, power_architecture="grokfast"
        ),
        loss=LossConfig(name="log1p_ce"),
        optimizer=OptimizerConfig(
            name=opt_name,  # type: ignore[arg-type]
            lr=0.02 if opt_name != "grokfast_ema" else 1e-3,
            aux_lr=1e-3,
            kfac_refresh_k=3,
            kfac_pre_normalize_b=False,
            warmup_steps=4,
        ),
    )
    # 1. Uninterrupted 0 -> 20 reference run.
    ref = run_experiment(
        ExperimentConfig(
            run_id=f"uninterrupted_{opt_name}",
            **base_kwargs,
            train=TrainConfig(
                seed=101, search_budget=10, stability_horizon=10, eval_every_early=10, mech_eval_every=20,
                device="cpu", log_dir=str(tmp_path / "logs"), results_dir=str(tmp_path / "results"),
                checkpoint_dir=str(tmp_path / "ckpts"),
            ),
        )
    )

    # 2. Run 0 -> 20 with periodic snapshot at step 10, preserving a copy of the snapshot at step 10.
    snap_path = tmp_path / "ckpts" / "v2_atomic" / f"snap_{opt_name}.resume.pt"
    # Simulate an interrupted job by running a 0 -> 10 job with checkpoint_every_steps=0? No: test the
    # REAL periodic snapshot code path by running search=10, horiz=10 with checkpoint_every_steps=10
    # and interrupting via monkeypatch or running a 0 -> 11 budget? Cleaner: run search=5, horiz=6
    # (total=11) with eval_every_early=10, checkpoint_every_steps=10, grab snapshot before cleanup?
    # Even better: test both (a) snapshot written atomically at step 10 and (b) resuming from it!
    import fastgrok.trainer as tr_mod

    orig_remove = tr_mod._remove_resume_bundle
    tr_mod._remove_resume_bundle = lambda _p: None  # Keep .resume.* snapshot to simulate mid-run state
    try:
        run_experiment(
            ExperimentConfig(
                run_id=f"snap_{opt_name}",
                **base_kwargs,
                train=TrainConfig(
                    seed=101, search_budget=10, stability_horizon=10, eval_every_early=10, mech_eval_every=20,
                    checkpoint_every_steps=10, device="cpu",
                    log_dir=str(tmp_path / "logs"), results_dir=str(tmp_path / "results"),
                    checkpoint_dir=str(tmp_path / "ckpts"),
                ),
            )
        )
    finally:
        tr_mod._remove_resume_bundle = orig_remove

    assert snap_path.exists()
    assert snap_path.with_suffix(".opt.pt").exists()
    assert snap_path.with_suffix(".meta.json").exists()

    # 3. Resume from the periodic atomic step-10 snapshot to step 20.
    resumed = run_experiment(
        ExperimentConfig(
            run_id=f"resumed_{opt_name}",
            **base_kwargs,
            train=TrainConfig(
                seed=101, search_budget=10, stability_horizon=10, eval_every_early=10, mech_eval_every=20,
                resume_from=str(snap_path), device="cpu",
                log_dir=str(tmp_path / "logs"), results_dir=str(tmp_path / "results"),
                checkpoint_dir=str(tmp_path / "ckpts"),
            ),
        )
    )
    assert resumed["resumed_at_step"] == 10
    assert resumed["steps_executed"] == 20
    assert resumed["provenance"]["init_weight_sha256"] == ref["provenance"]["init_weight_sha256"]
    assert abs(resumed["eval_history"][-1]["train_loss_fp64"] - ref["eval_history"][-1]["train_loss_fp64"]) < 1e-6
    assert abs(resumed["eval_history"][-1]["test_loss_fp64"] - ref["eval_history"][-1]["test_loss_fp64"]) < 1e-6


def test_v2_periodic_atomic_resume_cuda(tmp_path: Path):
    """Verify atomic periodic crash-recovery continuation on CUDA when available."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    import fastgrok.trainer as tr_mod

    common = dict(
        stage="v2_cuda_resume",
        track="1A",
        task=TaskConfig(name="mod_add_nanda", modulus=17, train_fraction=0.5, split_seed=101),
        model=ModelConfig(name="nanda_1l", d_model=16, num_heads=2, num_layers=1, d_mlp=32),
        loss=LossConfig(name="log1p_ce"),
        optimizer=OptimizerConfig(name="angular_muown", lr=0.05, aux_lr=2e-3, weight_decay=0.2, warmup_steps=5),
    )
    ref = run_experiment(
        ExperimentConfig(
            run_id="cuda_ref",
            **common,
            train=TrainConfig(
                seed=101, search_budget=10, stability_horizon=10, eval_every_early=10, mech_eval_every=20,
                device="cuda", log_dir=str(tmp_path / "logs"), results_dir=str(tmp_path / "results"),
                checkpoint_dir=str(tmp_path / "ckpts"),
            ),
        )
    )
    snap_path = tmp_path / "ckpts" / "v2_cuda_resume" / "cuda_snap.resume.pt"
    orig_remove = tr_mod._remove_resume_bundle
    tr_mod._remove_resume_bundle = lambda _p: None
    try:
        run_experiment(
            ExperimentConfig(
                run_id="cuda_snap",
                **common,
                train=TrainConfig(
                    seed=101, search_budget=10, stability_horizon=10, eval_every_early=10, mech_eval_every=20,
                    checkpoint_every_steps=10, device="cuda",
                    log_dir=str(tmp_path / "logs"), results_dir=str(tmp_path / "results"),
                    checkpoint_dir=str(tmp_path / "ckpts"),
                ),
            )
        )
    finally:
        tr_mod._remove_resume_bundle = orig_remove

    resumed = run_experiment(
        ExperimentConfig(
            run_id="cuda_resumed",
            **common,
            train=TrainConfig(
                seed=101, search_budget=10, stability_horizon=10, eval_every_early=10, mech_eval_every=20,
                resume_from=str(snap_path), device="cuda",
                log_dir=str(tmp_path / "logs"), results_dir=str(tmp_path / "results"),
                checkpoint_dir=str(tmp_path / "ckpts"),
            ),
        )
    )
    assert abs(resumed["eval_history"][-1]["train_loss_fp64"] - ref["eval_history"][-1]["train_loss_fp64"]) < 1e-5
    assert abs(resumed["eval_history"][-1]["test_loss_fp64"] - ref["eval_history"][-1]["test_loss_fp64"]) < 1e-5


def test_v2_stage_runner_enforces_lock_manifest_and_separate_namespace(tmp_path: Path):
    """Stage 6 must refuse to build without a lock manifest, and all v2 runs stay out of results/stage*."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_v2

    with pytest.raises(FileNotFoundError, match="pre-confirmation lock manifest"):
        run_v2.build_v2_s6_01_nanda(v2_root=tmp_path, manifest_path=tmp_path / "missing.json")

    diag_cfgs = run_v2.build_v2_s4r_diag(v2_root=tmp_path)
    assert len(diag_cfgs) == 5
    for cfg in diag_cfgs:
        assert "results\\v2" in cfg.train.results_dir or "results/v2" in cfg.train.results_dir
        assert cfg.train.checkpoint_every_steps == 1_000
        assert cfg.train.checkpoint_every_minutes == 10.0

    nanda_cfgs = run_v2.build_v2_s4r_nanda(v2_root=tmp_path)
    assert len(nanda_cfgs) == 39
    assert {c.train.seed for c in nanda_cfgs} == {101, 102, 103}

    readout_cfgs = run_v2.build_v2_s5_00_readout(v2_root=tmp_path)
    assert len(readout_cfgs) == 42
    assert {c.train.seed for c in readout_cfgs} == {101, 102, 103}

    ablation_cfgs = run_v2.build_v2_s5_01_ablations(v2_root=tmp_path)
    assert {c.train.seed for c in ablation_cfgs} == {101, 102, 103, 104, 105}

