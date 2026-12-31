"""Modular staged experiment runner following `reports/preregistration.md` & `reports/runs.md`.

Global context:
    Orchestrates reproducible staged runs from Stage 1 (single-seed Candidate A pilot)
    through Stage 7 (alternative methods) with `--skip-existing` resume safety, optional
    live dashboard streaming (`--dashboard-url http://127.0.0.1:8765`), and strict
    separation of screening seeds `{101..105}` from confirmation seeds `{0..19}`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from fastgrok.config import (
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimizerConfig,
    TaskConfig,
    TrainConfig,
)
from fastgrok.pipeline import run_experiment


def nanda_p113_task(seed: int, train_fraction: float = 0.30, name: str = "mod_add_nanda") -> TaskConfig:
    """Canonical Nanda et al. (2023) mod-113 task (30% split, full-batch)."""
    return TaskConfig(
        name=name,  # type: ignore[arg-type]
        modulus=113,
        train_fraction=train_fraction,
        split_seed=seed,
        batch_size=None,
    )


def nanda_1l_model(**overrides: Any) -> ModelConfig:
    """Canonical bias-free Nanda 1-layer Transformer (226,048 params, Janati 2608.07436)."""
    kwargs: dict[str, Any] = dict(
        name="nanda_1l",
        d_model=128,
        num_heads=4,
        num_layers=1,
        d_mlp=512,
        mlp_bias=False,
    )
    kwargs.update(overrides)
    return ModelConfig(**kwargs)


def power_p97_task(
    seed: int,
    train_fraction: float = 0.50,
    batch_size: int | None = 512,
    name: str = "mod_add_power",
) -> TaskConfig:
    """Canonical Power et al. (2022) mod-97 task (50% or 30% split, BS=512 or full-batch)."""
    return TaskConfig(
        name=name,  # type: ignore[arg-type]
        modulus=97,
        train_fraction=train_fraction,
        split_seed=seed,
        batch_size=batch_size,
        drop_last=False,
        power_exact_vocab_logits=True,
    )


def power_2l_model(**overrides: Any) -> ModelConfig:
    """Canonical Power 2-layer Pre-LN GELU Transformer (422,784 params, grokfast/cliptogrok)."""
    kwargs: dict[str, Any] = dict(
        name="power_2l",
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_mlp=512,
    )
    kwargs.update(overrides)
    return ModelConfig(**kwargs)


def s5_power_task(seed: int, train_fraction: float = 0.50, batch_size: int = 960) -> TaskConfig:
    """Canonical non-abelian S_5 permutation composition negative control (14,400 pairs)."""
    return TaskConfig(
        name="s5_power",
        modulus=120,
        train_fraction=train_fraction,
        split_seed=seed,
        batch_size=batch_size,
        drop_last=False,
        power_exact_vocab_logits=True,
    )


def build_stage1_configs(dashboard_url: str | None = None) -> list[ExperimentConfig]:
    """Stage 1 (`S1-01`): Single-seed screening pilot (`seed=101`) of locked Candidate A."""
    seed = 101
    return [
        ExperimentConfig(
            run_id="S1-01_candA_go_muon_pe5_rowclip_s101",
            stage="stage1",
            track="1A",
            method_label="Candidate A: Go-MUON (PolarExp-5, K=4) + RowClip (c=4.0) + log1p-CE",
            notes="Stage 1 single-seed screening pilot on Nanda 1L p=113 30% full-batch (init_norm=None).",
            task=nanda_p113_task(seed=seed),
            model=nanda_1l_model(),
            loss=LossConfig(name="log1p_ce"),
            optimizer=OptimizerConfig(
                name="go_muon",
                lr=0.08,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.8,
                warmup_steps=10,
                polar_method="polar_express",
                polar_steps=5,
                polar_dtype="float32",
                spectral_scale=True,
                kfac_refresh_k=4,
                kfac_beta_b=0.97,
                kfac_eig_floor=1e-6,
                row_clip_max_norm=4.0,
                row_clip_1d=False,
            ),
            train=TrainConfig(
                seed=seed,
                search_budget=5_000,
                stability_horizon=5_000,
                eval_every_early=10,
                eval_early_until=2_000,
                eval_every_late=50,
                mech_eval_every=250,
                execution_mode="gpu_resident",
                device="cuda",
                save_checkpoint=True,
                live_dashboard_url=dashboard_url,
            ),
        )
    ]


def _make_nanda_screen(
    run_id: str,
    stage: str,
    track: str,
    method_label: str,
    opt: OptimizerConfig,
    loss: LossConfig | None = None,
    seed: int = 101,
    search_budget: int = 10_000,
    stability_horizon: int = 5_000,
    mech_eval_every: int = 1_000,
    save_checkpoint: bool = False,
    task_name: str = "mod_add_nanda",
    notes: str = "",
    dashboard_url: str | None = None,
) -> ExperimentConfig:
    """Factory for symmetric Rev. 3 Nanda 1L p=113 screening/control runs."""
    return ExperimentConfig(
        run_id=run_id,
        stage=stage,
        track=track,  # type: ignore[arg-type]
        method_label=method_label,
        notes=notes,
        task=nanda_p113_task(seed=seed, name=task_name),
        model=nanda_1l_model(),
        loss=loss or LossConfig(name="log1p_ce"),
        optimizer=opt,
        train=TrainConfig(
            seed=seed,
            search_budget=search_budget,
            stability_horizon=stability_horizon,
            eval_every_early=10,
            eval_early_until=2_000,
            eval_every_late=50,
            mech_eval_every=mech_eval_every,
            execution_mode="gpu_resident",
            device="cuda",
            save_checkpoint=save_checkpoint,
            live_dashboard_url=dashboard_url,
        ),
    )


def build_stage2a_configs(dashboard_url: str | None = None) -> list[ExperimentConfig]:
    """Stage 2a (`S2-01`..`S2-03`): Random-label control + fastest Track 1A/1B baselines (seed=101, sorted fastest-first)."""
    s = 101
    cfgs: list[ExperimentConfig] = [
        # S2-01: Mandatory Random-Label Anti-Leakage Control (~1.5 min)
        _make_nanda_screen(
            "S2-01_ctrl_random_label_candA_s101",
            "stage2",
            "control",
            "Control: Random-Label Anti-Leakage (Candidate A)",
            OptimizerConfig(
                name="go_muon",
                lr=0.08,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                row_clip_max_norm=4.0,
            ),
            seed=s,
            search_budget=1_500,
            stability_horizon=500,
            mech_eval_every=500,
            task_name="random_label_nanda",
            notes="Anti-leakage negative control: train_acc must hit 1.0 while test_acc stays near 1/113 (~0.88%).",
            dashboard_url=dashboard_url,
        ),
        # --- Fast 11-13 ms/step baselines (AdamW, AdamW+RowClip, Lion, Lion+RowClip, OrthoGrad, Grokfast, GradNorm, StableMax) ---
        _make_nanda_screen(
            "S2-02_adamw_lr1e-3_wd1.0_s101",
            "stage2",
            "1A",
            "AdamW (lr=1e-3, wd=1.0) + log1p-CE",
            OptimizerConfig(name="adamw", lr=1e-3, weight_decay=1.0, beta1=0.9, beta2=0.98),
            seed=s,
            notes="Canonical Nanda (2023) baseline on Rev. 2/3 grid.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_adamw_lr1e-3_wd3.0_s101",
            "stage2",
            "1A",
            "AdamW (lr=1e-3, wd=3.0) + log1p-CE",
            OptimizerConfig(name="adamw", lr=1e-3, weight_decay=3.0, beta1=0.9, beta2=0.98),
            seed=s,
            save_checkpoint=True,
            notes="Janati et al. (2026) Goldilocks AdamW baseline.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_adamw_lr3e-3_wd3.0_s101",
            "stage2",
            "1A",
            "AdamW (lr=3e-3, wd=3.0) + log1p-CE",
            OptimizerConfig(name="adamw", lr=3e-3, weight_decay=3.0, beta1=0.9, beta2=0.98),
            seed=s,
            notes="High-LR Goldilocks AdamW baseline.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_adamw_rowclip_c4.0_lr3e-3_wd1.0_s101",
            "stage2",
            "1A",
            "AdamW + RowClip (c=4.0, init=None) + log1p-CE",
            OptimizerConfig(name="adamw", lr=3e-3, weight_decay=1.0, beta1=0.9, beta2=0.98, row_clip_max_norm=4.0),
            seed=s,
            notes="Symmetric Rev. 3 RowClip baseline on AdamW (init_norm=None).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_lion_noclip_lr3e-4_wd1.0_s101",
            "stage2",
            "1A",
            "Lion (no-clip, lr=3e-4, wd=1.0) + log1p-CE",
            OptimizerConfig(name="lion", lr=3e-4, weight_decay=1.0, beta1=0.9, beta2=0.97),
            seed=s,
            notes="Lion no-clip baseline isolating RowClip contribution.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_lion_rowclip_c2.0_lr1e-3_wd0.0_s101",
            "stage2",
            "1A",
            "Lion + RowClip (c=2.0, init=None) + log1p-CE",
            OptimizerConfig(name="lion", lr=1e-3, weight_decay=0.0, beta1=0.9, beta2=0.97, row_clip_max_norm=2.0),
            seed=s,
            notes="Clip to Grok (cliptogrok) recipe adapted to Track 1A init_norm=None (c=2.0).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_lion_rowclip_c4.0_lr1e-3_wd0.1_s101",
            "stage2",
            "1A",
            "Lion + RowClip (c=4.0, lr=1e-3, wd=0.1, init=None) + log1p-CE",
            OptimizerConfig(name="lion", lr=1e-3, weight_decay=0.1, beta1=0.9, beta2=0.97, row_clip_max_norm=4.0),
            seed=s,
            save_checkpoint=True,
            notes="Symmetric Rev. 3 expanded RowClip (c=4.0) for Lion.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_orthograd_adamw_lr3e-3_s101",
            "stage2",
            "1A",
            "OrthoGrad + AdamW (lr=3e-3, wd=0) + log1p-CE",
            OptimizerConfig(name="orthograd_adamw", lr=3e-3, weight_decay=0.0, beta1=0.9, beta2=0.98),
            seed=s,
            save_checkpoint=True,
            notes="Prieto et al. (ICLR 2025) OrthoGrad + AdamW baseline.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_orthograd_sgd_lr3e-2_s101",
            "stage2",
            "1A",
            "OrthoGrad + SGD (lr=3e-2, wd=0) + log1p-CE",
            OptimizerConfig(name="orthograd_sgd", lr=3e-2, momentum=0.0, weight_decay=0.0),
            seed=s,
            notes="Prieto et al. (ICLR 2025) OrthoGrad + SGD baseline.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_grokfast_ema_lr1e-3_wd1.0_s101",
            "stage2",
            "1A",
            "Grokfast-EMA (a=0.98, l=2.0) + AdamW (wd=1.0) + log1p-CE",
            OptimizerConfig(
                name="grokfast_ema",
                lr=1e-3,
                weight_decay=1.0,
                beta1=0.9,
                beta2=0.98,
                grokfast_alpha=0.98,
                grokfast_lamb=2.0,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Lee et al. (2024) Grokfast-EMA baseline.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_gradnorm_adamw_lr1e-3_wd1.0_s101",
            "stage2",
            "1A",
            "GradNorm + AdamW (lr=1e-3, wd=1.0) + log1p-CE",
            OptimizerConfig(name="gradnorm_adamw", lr=1e-3, weight_decay=1.0, beta1=0.9, beta2=0.98, gradnorm_c=1.0),
            seed=s,
            notes="Plain L2 GradNorm control (NeuralGrok ablation).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-03_stablemax_adamw_lr3e-3_wd0_s101",
            "stage2",
            "1B",
            "StableMax + AdamW (lr=3e-3, wd=0)",
            OptimizerConfig(name="adamw", lr=3e-3, weight_decay=0.0, beta1=0.9, beta2=0.98),
            loss=LossConfig(name="stablemax"),
            seed=s,
            notes="Prieto et al. (ICLR 2025) StableMax Track 1B baseline.",
            dashboard_url=dashboard_url,
        ),
        # --- Medium 22-30 ms/step spectral & second-order baselines (Muon, fp64-CE ctrl, stock-CE ctrl, Lean5, SOAP, EGD-RSVD) ---
        _make_nanda_screen(
            "S2-02_muon_ns5_lr0.02_wd0.1_alr1e-3_s101",
            "stage2",
            "1A",
            "Muon (NS-5, lr=0.02, wd=0.1, aux=1e-3) + log1p-CE",
            OptimizerConfig(
                name="muon",
                lr=0.02,
                aux_lr=1e-3,
                weight_decay=0.1,
                aux_weight_decay=1.0,
                momentum=0.95,
                polar_method="ns5",
                polar_steps=5,
            ),
            seed=s,
            notes="Janati et al. (2026) Muon + log1p-CE baseline (Rev. 2 grid).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_s101",
            "stage2",
            "1A",
            "Muon (PolarExp-5, lr=0.04, wd=0.2, aux=4e-3) + log1p-CE",
            OptimizerConfig(
                name="muon",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.2,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Symmetric Rev. 3 expanded-grid Muon baseline.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_fp64ce_s101",
            "stage2",
            "control",
            "Control: Muon (PolarExp-5) + exact fp64-CE",
            OptimizerConfig(
                name="muon",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.2,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
            ),
            loss=LossConfig(name="fp64_ce"),
            seed=s,
            notes="Exact float64-CE numerical precision parity control vs log1p-CE.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_stockce_s101",
            "stage2",
            "control",
            "Control: Muon (PolarExp-5) + stock fp32 CE",
            OptimizerConfig(
                name="muon",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.2,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
            ),
            loss=LossConfig(name="stock_ce"),
            seed=s,
            notes="H_2 collapse control: stock float32 F.cross_entropy on Muon.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_lean5_lr0.04_wd0.2_alr4e-3_s101",
            "stage2",
            "1A",
            "Lean5 (unit scale, lr=0.04, wd=0.2) + log1p-CE",
            OptimizerConfig(
                name="lean5",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.2,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="ns5",
                polar_steps=5,
                spectral_scale=False,
            ),
            seed=s,
            notes="Wang (2026) Lean5 unit-scale baseline on symmetric Rev. 3 grid.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_soap_lr3e-3_wd0.5_s101",
            "stage2",
            "1A",
            "SOAP (lr=3e-3, wd=0.5) + log1p-CE",
            OptimizerConfig(
                name="soap",
                lr=3e-3,
                aux_lr=3e-3,
                weight_decay=0.5,
                aux_weight_decay=1.0,
                beta1=0.9,
                beta2=0.98,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Vyas et al. (2024) SOAP second-order baseline (Emerging-Optimizers).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_egd_rsvd36_lr1e-3_wd1.0_s101",
            "stage2",
            "1A",
            "EGD-RSVD (r=36) + AdamW (lr=1e-3, wd=1.0) + log1p-CE",
            OptimizerConfig(name="egd_rsvd", lr=1e-3, weight_decay=1.0, beta1=0.9, beta2=0.98, egd_rank=36),
            seed=s,
            notes="Saheb Pasand & Dohmatob (ICLR 2026) EGD-RSVD baseline.",
            dashboard_url=dashboard_url,
        ),
    ]
    return cfgs


def build_stage2b_configs(dashboard_url: str | None = None) -> list[ExperimentConfig]:
    """Stage 2b (`S2-02`): Fair Goldilocks high-LR baseline checks + paired Go-MUON controls (seed=101)."""
    s = 101
    return [
        # Fair Goldilocks lr=3e-3, wd=3.0 checks so no baseline is handicapped by lr=1e-3!
        _make_nanda_screen(
            "S2-02_adamw_lr3e-3_wd5.0_s101",
            "stage2",
            "1A",
            "AdamW (lr=3e-3, wd=5.0) + log1p-CE",
            OptimizerConfig(name="adamw", lr=3e-3, weight_decay=5.0, beta1=0.9, beta2=0.98),
            seed=s,
            save_checkpoint=True,
            notes="Upper Goldilocks WD check for AdamW.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_adamw_rowclip_c4.0_lr3e-3_wd3.0_s101",
            "stage2",
            "1A",
            "AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0, init=None) + log1p-CE",
            OptimizerConfig(name="adamw", lr=3e-3, weight_decay=3.0, beta1=0.9, beta2=0.98, row_clip_max_norm=4.0),
            seed=s,
            notes="Fair paired RowClip check on top of Goldilocks AdamW (lr=3e-3, wd=3.0).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_grokfast_ema_lr3e-3_wd3.0_s101",
            "stage2",
            "1A",
            "Grokfast-EMA (a=0.98, l=2.0) + AdamW (lr=3e-3, wd=3.0) + log1p-CE",
            OptimizerConfig(
                name="grokfast_ema",
                lr=3e-3,
                weight_decay=3.0,
                beta1=0.9,
                beta2=0.98,
                grokfast_alpha=0.98,
                grokfast_lamb=2.0,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Fair Goldilocks lr=3e-3, wd=3.0 Grokfast-EMA check.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_gradnorm_adamw_lr3e-3_wd3.0_s101",
            "stage2",
            "1A",
            "GradNorm + AdamW (lr=3e-3, wd=3.0) + log1p-CE",
            OptimizerConfig(name="gradnorm_adamw", lr=3e-3, weight_decay=3.0, beta1=0.9, beta2=0.98, gradnorm_c=1.0),
            seed=s,
            notes="Fair Goldilocks lr=3e-3, wd=3.0 plain L2 GradNorm check.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_orthograd_adamw_lr1e-2_s101",
            "stage2",
            "1A",
            "OrthoGrad + AdamW (lr=1e-2, wd=0) + log1p-CE",
            OptimizerConfig(name="orthograd_adamw", lr=1e-2, weight_decay=0.0, beta1=0.9, beta2=0.98),
            seed=s,
            notes="High-LR OrthoGrad + AdamW screening check.",
            dashboard_url=dashboard_url,
        ),
        # Paired Go-MUON controls (no-clip PolarExp-5, Exact SVD + log1p-CE, Exact SVD + stock-CE)
        _make_nanda_screen(
            "S2-02_go_muon_pe5_noclip_lr0.08_wd0.25_s101",
            "stage2",
            "1A",
            "Go-MUON (PolarExp-5, K=4, no-clip) + log1p-CE",
            OptimizerConfig(
                name="go_muon",
                lr=0.08,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=None,
            ),
            seed=s,
            search_budget=5_000,
            stability_horizon=5_000,
            mech_eval_every=500,
            save_checkpoint=True,
            notes="Direct paired no-clip Go-MUON control vs S1-01 (c=4.0).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_go_muon_svd_noclip_lr0.08_wd0.25_log1p_s101",
            "stage2",
            "1A",
            "Go-MUON (Exact SVD, K=4, no-clip) + log1p-CE",
            OptimizerConfig(
                name="go_muon",
                lr=0.08,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="svd",
                row_clip_max_norm=None,
            ),
            seed=s,
            search_budget=5_000,
            stability_horizon=5_000,
            mech_eval_every=500,
            notes="H_3a wall-clock & accuracy control: exact compact SVD vs Polar Express 5.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S2-02_go_muon_svd_noclip_lr0.08_wd0.25_stockce_s101",
            "stage2",
            "control",
            "Control: Go-MUON (Exact SVD, K=4, no-clip) + stock fp32 CE",
            OptimizerConfig(
                name="go_muon",
                lr=0.08,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="svd",
                row_clip_max_norm=None,
            ),
            loss=LossConfig(name="stock_ce"),
            seed=s,
            search_budget=5_000,
            stability_horizon=5_000,
            mech_eval_every=500,
            notes="H_2 collapse control reproducing vanilla Che (2026) Go-MUON with stock fp32 CE.",
            dashboard_url=dashboard_url,
        ),
    ]


def build_stage3_main_configs(dashboard_url: str | None = None) -> list[ExperimentConfig]:
    """Stage 3 (`S3-01`): Candidate B spectral pool + Candidate A smoothness sweep (seed=101, uniform 10k+5k)."""
    s = 101
    cfgs: list[ExperimentConfig] = [
        # --- Candidate B Pool: Muon (PolarExp-5) ---
        _make_nanda_screen(
            "S3-01_candB_muon_pe5_lr0.04_wd0.2_clip4_s101",
            "stage3",
            "1A",
            "CandB-Pool: Muon (PE5, lr=0.04, wd=0.2) + RowClip (c=4.0) + log1p-CE",
            OptimizerConfig(
                name="muon",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.2,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=4.0,
            ),
            seed=s,
            notes="Direct paired RowClip (c=4.0, init_norm=None) test on Stage 2's 2,200-step Muon PE5.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candB_muon_pe5_lr0.06_wd0.25_noclip_s101",
            "stage3",
            "1A",
            "CandB-Pool: Muon (PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE",
            OptimizerConfig(
                name="muon",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=None,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Upper Rev. 3 Goldilocks LR/WD screening for Muon PE5.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candB_muon_pe5_lr0.06_wd0.25_clip4_s101",
            "stage3",
            "1A",
            "CandB-Pool: Muon (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE",
            OptimizerConfig(
                name="muon",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=4.0,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Muon PE5 + RowClip (c=4.0) at lr=0.06, wd=0.25.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candB_muon_pe5_lr0.06_wd0.50_noclip_s101",
            "stage3",
            "1A",
            "CandB-Pool: Muon (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE",
            OptimizerConfig(
                name="muon",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.50,
                aux_weight_decay=1.0,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=None,
            ),
            seed=s,
            notes="Upper Rev. 3 spectral WD=0.50 boundary test for Muon PE5.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candB_muon_pe5_lr0.06_wd0.25_ogiface_s101",
            "stage3",
            "1A",
            "CandB-Pool: Muon (PE5, lr=0.06, wd=0.25) + OrthoGrad-Interface + log1p-CE",
            OptimizerConfig(
                name="muon",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.0,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
                use_orthograd_interface=True,
            ),
            seed=s,
            notes="Composable OrthoGrad on embeddings/readout paired with Muon PE5.",
            dashboard_url=dashboard_url,
        ),
        # --- Candidate B Pool: NorMuon (AdaptiveMuon, PolarExp-5) ---
        _make_nanda_screen(
            "S3-01_candB_normuon_pe5_lr0.04_wd0.2_noclip_s101",
            "stage3",
            "1A",
            "CandB-Pool: NorMuon (PE5, lr=0.04, wd=0.2, no-clip) + log1p-CE",
            OptimizerConfig(
                name="normuon",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.2,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
            ),
            seed=s,
            notes="NorMuon (EO AdaptiveMuon) matched to Muon lr=0.04, wd=0.2.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candB_normuon_pe5_lr0.06_wd0.25_noclip_s101",
            "stage3",
            "1A",
            "CandB-Pool: NorMuon (PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE",
            OptimizerConfig(
                name="normuon",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
            ),
            seed=s,
            save_checkpoint=True,
            notes="NorMuon (EO AdaptiveMuon) at lr=0.06, wd=0.25.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candB_normuon_pe5_lr0.06_wd0.25_clip4_s101",
            "stage3",
            "1A",
            "CandB-Pool: NorMuon (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE",
            OptimizerConfig(
                name="normuon",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=4.0,
            ),
            seed=s,
            notes="NorMuon + RowClip (c=4.0, init_norm=None).",
            dashboard_url=dashboard_url,
        ),
        # --- Candidate B Pool: AngularMuown (Oblique Manifold + Angular Decay, PolarExp-5) ---
        _make_nanda_screen(
            "S3-01_candB_angmuown_pe5_lr0.04_wd0.2_noclip_s101",
            "stage3",
            "1A",
            "CandB-Pool: AngularMuown (PE5, lr=0.04, wd=0.2, c_ang=1e-3) + log1p-CE",
            OptimizerConfig(
                name="angular_muown",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.2,
                aux_weight_decay=0.8,
                momentum=0.95,
                angular_c=0.001,
                angular_p=1.0,
                angular_warmup=200,
                polar_method="polar_express",
                polar_steps=5,
            ),
            seed=s,
            notes="Hubler et al. (2026) AngularMuown at lr=0.04, wd=0.2.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candB_angmuown_pe5_lr0.06_wd0.25_noclip_s101",
            "stage3",
            "1A",
            "CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, c_ang=2e-3) + log1p-CE",
            OptimizerConfig(
                name="angular_muown",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.95,
                angular_c=0.002,
                angular_p=1.0,
                angular_warmup=200,
                polar_method="polar_express",
                polar_steps=5,
            ),
            seed=s,
            save_checkpoint=True,
            notes="AngularMuown aggressive early step + smooth angular decay (c=2e-3).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candB_angmuown_pe5_lr0.06_wd0.25_clip4_s101",
            "stage3",
            "1A",
            "CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE",
            OptimizerConfig(
                name="angular_muown",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.95,
                angular_c=0.002,
                angular_p=1.0,
                angular_warmup=200,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=4.0,
            ),
            seed=s,
            notes="AngularMuown + RowClip (c=4.0, with per-step g/U re-sync).",
            dashboard_url=dashboard_url,
        ),
        # --- Candidate B Pool: MuonHyperball (Fixed Frobenius Sphere, PolarExp-5) ---
        _make_nanda_screen(
            "S3-01_candB_hyperball_pe5_lr0.04_s101",
            "stage3",
            "1A",
            "CandB-Pool: MuonHyperball (PE5, lr=0.04, init-radius) + log1p-CE",
            OptimizerConfig(
                name="muon_hyperball",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.0,
                aux_weight_decay=1.0,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
            ),
            seed=s,
            notes="EO MuonHyperball fixed-radius retraction at lr=0.04.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candB_hyperball_pe5_lr0.06_s101",
            "stage3",
            "1A",
            "CandB-Pool: MuonHyperball (PE5, lr=0.06, init-radius) + log1p-CE",
            OptimizerConfig(
                name="muon_hyperball",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.0,
                aux_weight_decay=1.0,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
            ),
            seed=s,
            notes="EO MuonHyperball fixed-radius retraction at lr=0.06.",
            dashboard_url=dashboard_url,
        ),
        # --- Candidate B Pool: Unscaled Cautious Muon (PolarExp-5) ---
        _make_nanda_screen(
            "S3-01_candB_cmuon_pe5_lr0.04_wd0.2_noclip_s101",
            "stage3",
            "1A",
            "CandB-Pool: Unscaled C-Muon (PE5, lr=0.04, wd=0.2, no-clip) + log1p-CE",
            OptimizerConfig(
                name="c_muon",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.2,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
            ),
            seed=s,
            notes="Liang et al. (2024/2026) unscaled decoupled-WD C-Muon at lr=0.04.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candB_cmuon_pe5_lr0.06_wd0.25_clip4_s101",
            "stage3",
            "1A",
            "CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE",
            OptimizerConfig(
                name="c_muon",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=4.0,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Unscaled C-Muon + RowClip (c=4.0) at lr=0.06, wd=0.25.",
            dashboard_url=dashboard_url,
        ),
        # --- Candidate A (Go-MUON PE5, K=4) Equilibrium-Smoothness Rev. 3 Sweep ---
        _make_nanda_screen(
            "S3-01_candA_go_muon_pe5_lr0.03_wd0.25_clip4_s101",
            "stage3",
            "1A",
            "CandA: Go-MUON (PE5, lr=0.03, wd=0.25) + RowClip (c=4.0) + log1p-CE",
            OptimizerConfig(
                name="go_muon",
                lr=0.03,
                aux_lr=3e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=4.0,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Tests equilibrium ripple elimination via lower constant lr=0.03 at fixed wd=0.25 (Rev. 3 grid).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candA_go_muon_pe5_lr0.03_wd0.25_noclip_s101",
            "stage3",
            "1A",
            "CandA: Go-MUON (PE5, lr=0.03, wd=0.25, no-clip) + log1p-CE",
            OptimizerConfig(
                name="go_muon",
                lr=0.03,
                aux_lr=3e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=None,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Paired no-clip Go-MUON equilibrium smoothness test at lr=0.03, wd=0.25.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s101",
            "stage3",
            "1A",
            "CandA: Go-MUON (PE5, lr=0.04, wd=0.25) + RowClip (c=4.0) + log1p-CE",
            OptimizerConfig(
                name="go_muon",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=4.0,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Go-MUON PE5 + RowClip at lr=0.04, wd=0.25 (half step ripple vs 0.08).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candA_go_muon_pe5_lr0.04_wd0.25_noclip_s101",
            "stage3",
            "1A",
            "CandA: Go-MUON (PE5, lr=0.04, wd=0.25, no-clip) + log1p-CE",
            OptimizerConfig(
                name="go_muon",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=None,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Paired no-clip Go-MUON PE5 at lr=0.04, wd=0.25.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candA_go_muon_pe5_lr0.06_wd0.25_noclip_s101",
            "stage3",
            "1A",
            "CandA: Go-MUON (PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE",
            OptimizerConfig(
                name="go_muon",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=None,
            ),
            seed=s,
            notes="Go-MUON PE5 no-clip intermediate lr=0.06, wd=0.25.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candA_go_muon_pe5_lr0.04_wd0.20_noclip_s101",
            "stage3",
            "1A",
            "CandA: Go-MUON (PE5, lr=0.04, wd=0.20, no-clip) + log1p-CE",
            OptimizerConfig(
                name="go_muon",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.20,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=None,
            ),
            seed=s,
            notes="Go-MUON PE5 no-clip at lr=0.04, wd=0.20 (matched to Muon PE5).",
            dashboard_url=dashboard_url,
        ),
    ]
    return cfgs


def build_stage3_baselines_configs(dashboard_url: str | None = None) -> list[ExperimentConfig]:
    """Stage 3 (`S3-00`): Review #4 M2 fair baseline grids + C3 centered-Fourier diagnostic (seed=101, fastest-first)."""
    s = 101
    return [
        # --- Fast 11-14 ms/step fair baselines ---
        _make_nanda_screen(
            "S3-00_base_stablemax_adamw_lr3e-3_wd3.0_s101",
            "stage3",
            "1B",
            "StableMax + AdamW (lr=3e-3, wd=3.0)",
            OptimizerConfig(name="adamw", lr=3e-3, weight_decay=3.0, beta1=0.9, beta2=0.98),
            loss=LossConfig(name="stablemax"),
            seed=s,
            notes="Review #4 M2: fair Goldilocks WD=3.0 match for StableMax Track 1B baseline.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-00_base_orthograd_stablemax_lr3e-3_wd0_s101",
            "stage3",
            "1B",
            "OrthoGrad + StableMax + AdamW (lr=3e-3, wd=0)",
            OptimizerConfig(name="orthograd_adamw", lr=3e-3, weight_decay=0.0, beta1=0.9, beta2=0.98),
            loss=LossConfig(name="stablemax"),
            seed=s,
            notes="Review #4 M2: Prieto et al. (ICLR 2025) flagship OrthoGrad + StableMax combination.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-00_base_grokfast_ema_a095_l5_lr3e-3_wd3_s101",
            "stage3",
            "1A",
            "Grokfast-EMA (a=0.95, l=5.0) + AdamW (lr=3e-3, wd=3.0) + log1p-CE",
            OptimizerConfig(
                name="grokfast_ema",
                lr=3e-3,
                weight_decay=3.0,
                beta1=0.9,
                beta2=0.98,
                grokfast_alpha=0.95,
                grokfast_lamb=5.0,
            ),
            seed=s,
            notes="Review #4 M2: second preregistered Grokfast grid cell (a=0.95, l=5.0) at Goldilocks AdamW.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-00_base_lion_rowclip_c4_lr1e-3_wd1.0_s101",
            "stage3",
            "1A",
            "Lion + RowClip (c=4.0, lr=1e-3, wd=1.0, init=None) + log1p-CE",
            OptimizerConfig(name="lion", lr=1e-3, weight_decay=1.0, beta1=0.9, beta2=0.97, row_clip_max_norm=4.0),
            seed=s,
            notes="Review #4 M2: fair WD=1.0 grid cell for Lion+RowClip on unnormalized Nanda 1L.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-00_base_lion_rowclip_c4_lr1e-3_wd3.0_s101",
            "stage3",
            "1A",
            "Lion + RowClip (c=4.0, lr=1e-3, wd=3.0, init=None) + log1p-CE",
            OptimizerConfig(name="lion", lr=1e-3, weight_decay=3.0, beta1=0.9, beta2=0.97, row_clip_max_norm=4.0),
            seed=s,
            save_checkpoint=True,
            notes="Review #4 M2: fair Goldilocks WD=3.0 grid cell for Lion+RowClip.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-00_base_lion_rowclip_c4_lr3e-3_wd1.0_s101",
            "stage3",
            "1A",
            "Lion + RowClip (c=4.0, lr=3e-3, wd=1.0, init=None) + log1p-CE",
            OptimizerConfig(name="lion", lr=3e-3, weight_decay=1.0, beta1=0.9, beta2=0.97, row_clip_max_norm=4.0),
            seed=s,
            notes="Review #4 M2: high-LR Lion+RowClip grid cell (lr=3e-3, wd=1.0).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-00_base_lion_rowclip_c4_lr3e-3_wd3.0_s101",
            "stage3",
            "1A",
            "Lion + RowClip (c=4.0, lr=3e-3, wd=3.0, init=None) + log1p-CE",
            OptimizerConfig(name="lion", lr=3e-3, weight_decay=3.0, beta1=0.9, beta2=0.97, row_clip_max_norm=4.0),
            seed=s,
            notes="Review #4 M2: high-LR + high-WD Lion+RowClip grid cell (lr=3e-3, wd=3.0).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-00_base_orthograd_sgd_lr0.1_mom0.9_s101",
            "stage3",
            "1A",
            "OrthoGrad + SGD (lr=0.1, mom=0.9, wd=0) + log1p-CE",
            OptimizerConfig(name="orthograd_sgd", lr=0.1, momentum=0.9, weight_decay=0.0),
            seed=s,
            notes="Review #4 M2: momentum-enabled OrthoGrad+SGD fair check.",
            dashboard_url=dashboard_url,
        ),
        # --- Slower 57-81 ms/step fair baselines + C3 centered-Fourier diagnostic ---
        _make_nanda_screen(
            "S3-00_base_egd_rsvd36_lr3e-3_wd3.0_s101",
            "stage3",
            "1A",
            "EGD-RSVD (r=36) + AdamW (lr=3e-3, wd=3.0) + log1p-CE",
            OptimizerConfig(name="egd_rsvd", lr=3e-3, weight_decay=3.0, beta1=0.9, beta2=0.98, egd_rank=36),
            seed=s,
            notes="Review #4 M2: fair Goldilocks lr=3e-3, wd=3.0 check for EGD-RSVD.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-00_base_soap_lr3e-3_wd1.0_s101",
            "stage3",
            "1A",
            "SOAP (lr=3e-3, wd=1.0, aux_wd=1.0) + log1p-CE",
            OptimizerConfig(
                name="soap",
                lr=3e-3,
                aux_lr=3e-3,
                weight_decay=1.0,
                aux_weight_decay=1.0,
                beta1=0.9,
                beta2=0.98,
            ),
            seed=s,
            notes="Review #4 M2: higher-WD SOAP fair grid cell (wd=1.0).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-00_base_soap_lr3e-3_wd3.0_s101",
            "stage3",
            "1A",
            "SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) + log1p-CE",
            OptimizerConfig(
                name="soap",
                lr=3e-3,
                aux_lr=3e-3,
                weight_decay=3.0,
                aux_weight_decay=3.0,
                beta1=0.9,
                beta2=0.98,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Review #4 M2: Goldilocks-matched WD=3.0 SOAP fair grid cell.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-00_diag_go_muon_svd_stockce_centered_s101",
            "stage3",
            "control",
            "Control: Go-MUON (Exact SVD, no-clip) + stock fp32 CE (centered DFT)",
            OptimizerConfig(
                name="go_muon",
                lr=0.08,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="svd",
                row_clip_max_norm=None,
            ),
            loss=LossConfig(name="stock_ce"),
            seed=s,
            search_budget=5_000,
            stability_horizon=5_000,
            mech_eval_every=500,
            save_checkpoint=True,
            notes="Review #4 C3 direct test: logs centered_family_power_share & common_mode_power_share on stock CE.",
            dashboard_url=dashboard_url,
        ),
    ]


def build_stage3_refinement_configs(dashboard_url: str | None = None) -> list[ExperimentConfig]:
    """Stage 3 (`S3-01b`): Symmetric paired clip/no-clip & WD boundary checks for top Candidate A/B finalists (seed=101)."""
    s = 101
    return [
        _make_nanda_screen(
            "S3-01_candB_cmuon_pe5_lr0.06_wd0.25_noclip_s101",
            "stage3",
            "1A",
            "CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE",
            OptimizerConfig(
                name="c_muon",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=None,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Direct paired no-clip check against C-Muon lr=0.06, wd=0.25 + RowClip (880 steps / 23.49s).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candB_cmuon_pe5_lr0.04_wd0.2_clip4_s101",
            "stage3",
            "1A",
            "CandB-Pool: Unscaled C-Muon (PE5, lr=0.04, wd=0.2) + RowClip (c=4.0) + log1p-CE",
            OptimizerConfig(
                name="c_muon",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.2,
                aux_weight_decay=0.8,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=4.0,
            ),
            seed=s,
            notes="Direct paired RowClip check against C-Muon lr=0.04, wd=0.2 no-clip (1,000 steps / 25.39s).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candB_cmuon_pe5_lr0.06_wd0.50_clip4_s101",
            "stage3",
            "1A",
            "CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.50) + RowClip (c=4.0) + log1p-CE",
            OptimizerConfig(
                name="c_muon",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.50,
                aux_weight_decay=1.0,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=4.0,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Upper Rev. 3 WD=0.50 check for C-Muon + RowClip.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candB_cmuon_pe5_lr0.06_wd0.50_noclip_s101",
            "stage3",
            "1A",
            "CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE",
            OptimizerConfig(
                name="c_muon",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.50,
                aux_weight_decay=1.0,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=None,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Upper Rev. 3 WD=0.50 check for C-Muon no-clip.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candA_go_muon_pe5_lr0.06_wd0.25_clip4_s101",
            "stage3",
            "1A",
            "CandA: Go-MUON (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE",
            OptimizerConfig(
                name="go_muon",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=4.0,
            ),
            seed=s,
            save_checkpoint=True,
            notes="Paired RowClip check at Go-MUON lr=0.06, wd=0.25 (no-clip hit T_f99=620, T_s99=1,900).",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candA_go_muon_pe5_lr0.04_wd0.20_clip4_s101",
            "stage3",
            "1A",
            "CandA: Go-MUON (PE5, lr=0.04, wd=0.20) + RowClip (c=4.0) + log1p-CE",
            OptimizerConfig(
                name="go_muon",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.20,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=4.0,
            ),
            seed=s,
            notes="Paired RowClip check at Go-MUON lr=0.04, wd=0.20.",
            dashboard_url=dashboard_url,
        ),
    ]


def build_stage3_track1b_configs(dashboard_url: str | None = None) -> list[ExperimentConfig]:
    """Stage 3 (`S3-02`): Track 1B alternative losses & R2G regularizer on Candidate A/B finalists (seed=101)."""
    s = 101
    cmuon_opt = OptimizerConfig(
        name="c_muon",
        lr=0.06,
        aux_lr=4e-3,
        weight_decay=0.25,
        aux_weight_decay=0.8,
        momentum=0.95,
        polar_method="polar_express",
        polar_steps=5,
        row_clip_max_norm=4.0,
    )
    gomuon_opt = OptimizerConfig(
        name="go_muon",
        lr=0.04,
        aux_lr=4e-3,
        weight_decay=0.25,
        aux_weight_decay=0.8,
        momentum=0.8,
        kfac_refresh_k=4,
        polar_method="polar_express",
        polar_steps=5,
        row_clip_max_norm=4.0,
    )
    return [
        _make_nanda_screen(
            "S3-02_track1b_cmuon_stablemax_s101",
            "stage3",
            "1B",
            "Track 1B: Unscaled C-Muon (PE5) + RowClip + StableMax",
            cmuon_opt,
            loss=LossConfig(name="stablemax"),
            seed=s,
            notes="Track 1B StableMax loss paired with Candidate B leader.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-02_track1b_cmuon_harmonic_n1_s101",
            "stage3",
            "1B",
            "Track 1B: Unscaled C-Muon (PE5) + RowClip + Harmonic (n=1)",
            cmuon_opt,
            loss=LossConfig(name="harmonic", harmonic_exponent=1.0),
            seed=s,
            notes="Track 1B Baek et al. (2025) Harmonic Loss (n=1) paired with Candidate B leader.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-02_track1b_cmuon_harmonic_n2_s101",
            "stage3",
            "1B",
            "Track 1B: Unscaled C-Muon (PE5) + RowClip + Harmonic (n=2)",
            cmuon_opt,
            loss=LossConfig(name="harmonic", harmonic_exponent=2.0),
            seed=s,
            notes="Track 1B Baek et al. (2025) Harmonic Loss (n=2) paired with Candidate B leader.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-02_track1b_cmuon_r2g_s101",
            "stage3",
            "1B",
            "Track 1B: Unscaled C-Muon (PE5) + RowClip + R2G (a=0.08)",
            cmuon_opt,
            loss=LossConfig(name="r2g", r2g_alpha=0.08),
            seed=s,
            notes="Track 1B Tao et al. (2026) R2G repulsion (derangement, {a,b,=}) on Candidate B leader.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-02_track1b_gomuon_r2g_s101",
            "stage3",
            "1B",
            "Track 1B: Go-MUON (PE5, lr=0.04) + RowClip + R2G (a=0.08)",
            gomuon_opt,
            loss=LossConfig(name="r2g", r2g_alpha=0.08),
            seed=s,
            notes="Track 1B Tao et al. (2026) R2G repulsion on Candidate A leader.",
            dashboard_url=dashboard_url,
        ),
    ]


def build_stage3_3seed_configs(dashboard_url: str | None = None) -> list[ExperimentConfig]:
    """Stage 3 (`S3-03`): Uniform 3-seed `{101, 102, 103}` selection gate & 3-seed fp64-CE parity (seeds 102 & 103)."""
    cfgs: list[ExperimentConfig] = [
        # Symmetric Rev. 3 wd=0.50 boundary checks for Go-MUON on seed=101 (matching Muon & C-Muon wd=0.50)
        _make_nanda_screen(
            "S3-01_candA_go_muon_pe5_lr0.04_wd0.50_noclip_s101",
            "stage3",
            "1A",
            "CandA: Go-MUON (PE5, lr=0.04, wd=0.50, no-clip) + log1p-CE",
            OptimizerConfig(
                name="go_muon",
                lr=0.04,
                aux_lr=4e-3,
                weight_decay=0.50,
                aux_weight_decay=1.0,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=None,
            ),
            seed=101,
            notes="Symmetric Rev. 3 upper WD=0.50 boundary check for Go-MUON.",
            dashboard_url=dashboard_url,
        ),
        _make_nanda_screen(
            "S3-01_candA_go_muon_pe5_lr0.06_wd0.50_noclip_s101",
            "stage3",
            "1A",
            "CandA: Go-MUON (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE",
            OptimizerConfig(
                name="go_muon",
                lr=0.06,
                aux_lr=4e-3,
                weight_decay=0.50,
                aux_weight_decay=1.0,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="polar_express",
                polar_steps=5,
                row_clip_max_norm=None,
            ),
            seed=101,
            notes="Symmetric Rev. 3 upper WD=0.50 boundary check for Go-MUON at lr=0.06.",
            dashboard_url=dashboard_url,
        ),
    ]
    # Fast-first across seeds 102 and 103 (completing {101, 102, 103} strictly disjoint from {0..19})
    for s in (102, 103):
        cfgs.extend(
            [
                _make_nanda_screen(
                    f"S3-03_adamw_lr3e-3_wd3.0_s{s}",
                    "stage3",
                    "1A",
                    "AdamW (lr=3e-3, wd=3.0) + log1p-CE",
                    OptimizerConfig(name="adamw", lr=3e-3, weight_decay=3.0, beta1=0.9, beta2=0.98),
                    seed=s,
                    notes="3-seed screening completion for Goldilocks AdamW.",
                    dashboard_url=dashboard_url,
                ),
                _make_nanda_screen(
                    f"S3-03_adamw_rowclip_c4.0_lr3e-3_wd3.0_s{s}",
                    "stage3",
                    "1A",
                    "AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0, init=None) + log1p-CE",
                    OptimizerConfig(name="adamw", lr=3e-3, weight_decay=3.0, beta1=0.9, beta2=0.98, row_clip_max_norm=4.0),
                    seed=s,
                    notes="3-seed screening completion for AdamW + RowClip (c=4.0).",
                    dashboard_url=dashboard_url,
                ),
                _make_nanda_screen(
                    f"S3-03_candB_cmuon_pe5_lr0.06_wd0.50_noclip_s{s}",
                    "stage3",
                    "1A",
                    "CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE",
                    OptimizerConfig(
                        name="c_muon",
                        lr=0.06,
                        aux_lr=4e-3,
                        weight_decay=0.50,
                        aux_weight_decay=1.0,
                        momentum=0.95,
                        polar_method="polar_express",
                        polar_steps=5,
                        row_clip_max_norm=None,
                    ),
                    seed=s,
                    notes="3-seed Candidate B selection gate: Unscaled C-Muon (lr=0.06, wd=0.50, no-clip).",
                    dashboard_url=dashboard_url,
                ),
                _make_nanda_screen(
                    f"S3-03_candB_cmuon_pe5_lr0.06_wd0.25_noclip_s{s}",
                    "stage3",
                    "1A",
                    "CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE",
                    OptimizerConfig(
                        name="c_muon",
                        lr=0.06,
                        aux_lr=4e-3,
                        weight_decay=0.25,
                        aux_weight_decay=0.8,
                        momentum=0.95,
                        polar_method="polar_express",
                        polar_steps=5,
                        row_clip_max_norm=None,
                    ),
                    seed=s,
                    notes="3-seed Candidate B selection gate: Unscaled C-Muon (lr=0.06, wd=0.25, no-clip).",
                    dashboard_url=dashboard_url,
                ),
                _make_nanda_screen(
                    f"S3-03_candB_cmuon_pe5_lr0.06_wd0.25_clip4_s{s}",
                    "stage3",
                    "1A",
                    "CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE",
                    OptimizerConfig(
                        name="c_muon",
                        lr=0.06,
                        aux_lr=4e-3,
                        weight_decay=0.25,
                        aux_weight_decay=0.8,
                        momentum=0.95,
                        polar_method="polar_express",
                        polar_steps=5,
                        row_clip_max_norm=4.0,
                    ),
                    seed=s,
                    notes="3-seed Candidate B selection gate: Unscaled C-Muon + RowClip (c=4.0).",
                    dashboard_url=dashboard_url,
                ),
                _make_nanda_screen(
                    f"S3-03_candB_muon_pe5_lr0.06_wd0.25_noclip_s{s}",
                    "stage3",
                    "1A",
                    "CandB-Pool: Muon (PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE",
                    OptimizerConfig(
                        name="muon",
                        lr=0.06,
                        aux_lr=4e-3,
                        weight_decay=0.25,
                        aux_weight_decay=0.8,
                        momentum=0.95,
                        polar_method="polar_express",
                        polar_steps=5,
                        row_clip_max_norm=None,
                    ),
                    seed=s,
                    notes="3-seed screening completion for expanded-grid Muon PE5 baseline.",
                    dashboard_url=dashboard_url,
                ),
                _make_nanda_screen(
                    f"S3-03_candB_angmuown_pe5_lr0.06_wd0.25_noclip_s{s}",
                    "stage3",
                    "1A",
                    "CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, c_ang=2e-3) + log1p-CE",
                    OptimizerConfig(
                        name="angular_muown",
                        lr=0.06,
                        aux_lr=4e-3,
                        weight_decay=0.25,
                        aux_weight_decay=0.8,
                        momentum=0.95,
                        angular_c=0.002,
                        angular_p=1.0,
                        angular_warmup=200,
                        polar_method="polar_express",
                        polar_steps=5,
                    ),
                    seed=s,
                    notes="3-seed Candidate B selection gate: AngularMuown runner-up.",
                    dashboard_url=dashboard_url,
                ),
                _make_nanda_screen(
                    f"S3-03_muon_pe5_lr0.04_wd0.2_log1p_s{s}",
                    "stage3",
                    "control",
                    "Control: Muon (PE5, lr=0.04, wd=0.2) + log1p-CE (fp64 parity)",
                    OptimizerConfig(
                        name="muon",
                        lr=0.04,
                        aux_lr=4e-3,
                        weight_decay=0.2,
                        aux_weight_decay=0.8,
                        momentum=0.95,
                        polar_method="polar_express",
                        polar_steps=5,
                    ),
                    loss=LossConfig(name="log1p_ce"),
                    seed=s,
                    notes="3-seed preregistered §4 numerical parity check: log1p-CE vs exact fp64-CE.",
                    dashboard_url=dashboard_url,
                ),
                _make_nanda_screen(
                    f"S3-03_muon_pe5_lr0.04_wd0.2_fp64ce_s{s}",
                    "stage3",
                    "control",
                    "Control: Muon (PE5, lr=0.04, wd=0.2) + exact fp64-CE",
                    OptimizerConfig(
                        name="muon",
                        lr=0.04,
                        aux_lr=4e-3,
                        weight_decay=0.2,
                        aux_weight_decay=0.8,
                        momentum=0.95,
                        polar_method="polar_express",
                        polar_steps=5,
                    ),
                    loss=LossConfig(name="fp64_ce"),
                    seed=s,
                    notes="3-seed preregistered §4 numerical parity check: exact fp64-CE control.",
                    dashboard_url=dashboard_url,
                ),
                _make_nanda_screen(
                    f"S3-03_candA_go_muon_pe5_lr0.04_wd0.20_noclip_s{s}",
                    "stage3",
                    "1A",
                    "CandA: Go-MUON (PE5, lr=0.04, wd=0.20, no-clip) + log1p-CE",
                    OptimizerConfig(
                        name="go_muon",
                        lr=0.04,
                        aux_lr=4e-3,
                        weight_decay=0.20,
                        aux_weight_decay=0.8,
                        momentum=0.8,
                        kfac_refresh_k=4,
                        polar_method="polar_express",
                        polar_steps=5,
                        row_clip_max_norm=None,
                    ),
                    seed=s,
                    notes="3-seed Candidate A selection gate: Go-MUON PE5 (lr=0.04, wd=0.20, no-clip).",
                    dashboard_url=dashboard_url,
                ),
                _make_nanda_screen(
                    f"S3-03_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s{s}",
                    "stage3",
                    "1A",
                    "CandA: Go-MUON (PE5, lr=0.04, wd=0.25) + RowClip (c=4.0) + log1p-CE",
                    OptimizerConfig(
                        name="go_muon",
                        lr=0.04,
                        aux_lr=4e-3,
                        weight_decay=0.25,
                        aux_weight_decay=0.8,
                        momentum=0.8,
                        kfac_refresh_k=4,
                        polar_method="polar_express",
                        polar_steps=5,
                        row_clip_max_norm=4.0,
                    ),
                    seed=s,
                    notes="3-seed Candidate A selection gate: Go-MUON PE5 + RowClip (c=4.0).",
                    dashboard_url=dashboard_url,
                ),
                _make_nanda_screen(
                    f"S3-03_base_soap_lr3e-3_wd3.0_s{s}",
                    "stage3",
                    "1A",
                    "SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) + log1p-CE",
                    OptimizerConfig(
                        name="soap",
                        lr=3e-3,
                        aux_lr=3e-3,
                        weight_decay=3.0,
                        aux_weight_decay=3.0,
                        beta1=0.9,
                        beta2=0.98,
                    ),
                    seed=s,
                    notes="3-seed screening completion for Goldilocks SOAP baseline.",
                    dashboard_url=dashboard_url,
                ),
            ]
        )
    return cfgs


def build_stage3b_closure_configs(dashboard_url: str | None = None) -> list[ExperimentConfig]:
    """Stage 3b (`S3-04`): Review #5 C2/C3/C4/M1/M2 symmetric confound & baseline closure on {101, 102, 103}."""
    cfgs: list[ExperimentConfig] = []

    # --- C4: Stable interior Goldilocks AdamW & AdamW+RowClip (12 ms/step, fastest first) ---
    for s in (101, 102, 103):
        cfgs.append(
            _make_nanda_screen(
                f"S3-04_base_adamw_lr3e-3_wd2.0_s{s}",
                "stage3",
                "1A",
                "AdamW (lr=3e-3, wd=2.0) + log1p-CE",
                OptimizerConfig(name="adamw", lr=3e-3, weight_decay=2.0, beta1=0.9, beta2=0.98),
                seed=s,
                notes="Review #5 C4: interior Goldilocks AdamW (wd=2.0) avoiding wd=3.0 slingshot cliff.",
                dashboard_url=dashboard_url,
            )
        )
        cfgs.append(
            _make_nanda_screen(
                f"S3-04_base_adamw_rowclip_c4_lr3e-3_wd2.0_s{s}",
                "stage3",
                "1A",
                "AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0, init=None) + log1p-CE",
                OptimizerConfig(name="adamw", lr=3e-3, weight_decay=2.0, beta1=0.9, beta2=0.98, row_clip_max_norm=4.0),
                seed=s,
                notes="Review #5 C4: interior Goldilocks AdamW + RowClip (wd=2.0).",
                dashboard_url=dashboard_url,
            )
        )
    for s in (101, 102):
        cfgs.append(
            _make_nanda_screen(
                f"S3-04_base_adamw_lr2e-3_wd3.0_s{s}",
                "stage3",
                "1A",
                "AdamW (lr=2e-3, wd=3.0) + log1p-CE",
                OptimizerConfig(name="adamw", lr=2e-3, weight_decay=3.0, beta1=0.9, beta2=0.98),
                seed=s,
                notes="Review #5 C4: lower-LR Goldilocks AdamW (lr=2e-3, wd=3.0).",
                dashboard_url=dashboard_url,
            )
        )

    # --- C3: Re-run Track 1B Harmonic Loss with FIXED Euclidean argmin evaluator (seed=101) ---
    cmuon_clip_opt = OptimizerConfig(
        name="c_muon",
        lr=0.06,
        aux_lr=4e-3,
        weight_decay=0.25,
        aux_weight_decay=0.8,
        momentum=0.95,
        polar_method="polar_express",
        polar_steps=5,
        row_clip_max_norm=4.0,
    )
    cfgs.extend(
        [
            _make_nanda_screen(
                "S3-02_track1b_cmuon_harmonic_n1_s101",
                "stage3",
                "1B",
                "Track 1B: Unscaled C-Muon (PE5) + RowClip + Harmonic (n=1, Euclidean eval)",
                cmuon_clip_opt,
                loss=LossConfig(name="harmonic", harmonic_exponent=1.0),
                seed=101,
                save_checkpoint=True,
                notes="Review #5 C3 fixed re-run: true Euclidean argmin evaluation of Harmonic (n=1).",
                dashboard_url=dashboard_url,
            ),
            _make_nanda_screen(
                "S3-02_track1b_cmuon_harmonic_n2_s101",
                "stage3",
                "1B",
                "Track 1B: Unscaled C-Muon (PE5) + RowClip + Harmonic (n=2, Euclidean eval)",
                cmuon_clip_opt,
                loss=LossConfig(name="harmonic", harmonic_exponent=2.0),
                seed=101,
                save_checkpoint=True,
                notes="Review #5 C3 fixed re-run: true Euclidean argmin evaluation of Harmonic (n=2).",
                dashboard_url=dashboard_url,
            ),
        ]
    )

    # --- C2: Effective-LR & relative-WD matched Muon (PE5) controls ---
    for lr_val, wd_val, awd_val, tag in [
        (0.08, 0.25, 0.8, "lr0.08_wd0.25"),
        (0.10, 0.35, 1.0, "lr0.10_wd0.35"),
        (0.10, 0.50, 1.0, "lr0.10_wd0.50"),
        (0.12, 0.50, 1.0, "lr0.12_wd0.50"),
    ]:
        cfgs.append(
            _make_nanda_screen(
                f"S3-04_ctrl_muon_pe5_{tag}_noclip_s101",
                "stage3",
                "1A",
                f"Muon (PE5, lr={lr_val}, wd={wd_val}, no-clip) + log1p-CE",
                OptimizerConfig(
                    name="muon",
                    lr=lr_val,
                    aux_lr=4e-3,
                    weight_decay=wd_val,
                    aux_weight_decay=awd_val,
                    momentum=0.95,
                    polar_method="polar_express",
                    polar_steps=5,
                ),
                seed=101,
                save_checkpoint=(tag == "lr0.10_wd0.35"),
                notes="Review #5 C2: effective-LR/relative-WD matched Muon control vs C-Muon c_scale (~1.4x-1.7x).",
                dashboard_url=dashboard_url,
            )
        )
    for s in (102, 103):
        cfgs.append(
            _make_nanda_screen(
                f"S3-04_base_muon_pe5_lr0.06_wd0.50_noclip_s{s}",
                "stage3",
                "1A",
                "Muon (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE",
                OptimizerConfig(
                    name="muon",
                    lr=0.06,
                    aux_lr=4e-3,
                    weight_decay=0.50,
                    aux_weight_decay=1.0,
                    momentum=0.95,
                    polar_method="polar_express",
                    polar_steps=5,
                ),
                seed=s,
                notes="Review #5 C2: exact 3-seed hyperparameter-matched Muon pair for C-Muon (lr=0.06, wd=0.50).",
                dashboard_url=dashboard_url,
            )
        )

    # --- M2: Symmetric 3-seed C-Muon (lr=0.06, wd=0.50) + RowClip (c=4.0) completion ---
    for s in (102, 103):
        cfgs.append(
            _make_nanda_screen(
                f"S3-04_candB_cmuon_pe5_lr0.06_wd0.50_clip4_s{s}",
                "stage3",
                "1A",
                "CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.50) + RowClip (c=4.0) + log1p-CE",
                OptimizerConfig(
                    name="c_muon",
                    lr=0.06,
                    aux_lr=4e-3,
                    weight_decay=0.50,
                    aux_weight_decay=1.0,
                    momentum=0.95,
                    polar_method="polar_express",
                    polar_steps=5,
                    row_clip_max_norm=4.0,
                ),
                seed=s,
                notes="Review #5 M2: completes 3-seed paired RowClip (c=4.0) comparison at C-Muon wd=0.50.",
                dashboard_url=dashboard_url,
            )
        )

    # --- C4: Symmetric AngularMuown (wd=0.50 across {101, 102, 103} + lr=0.10 check) ---
    for s in (101, 102, 103):
        cfgs.append(
            _make_nanda_screen(
                f"S3-04_candB_angmuown_pe5_lr0.06_wd0.50_noclip_s{s}",
                "stage3",
                "1A",
                "CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.50, c_ang=2e-3) + log1p-CE",
                OptimizerConfig(
                    name="angular_muown",
                    lr=0.06,
                    aux_lr=4e-3,
                    weight_decay=0.50,
                    aux_weight_decay=1.0,
                    momentum=0.95,
                    angular_c=0.002,
                    angular_p=1.0,
                    angular_warmup=200,
                    polar_method="polar_express",
                    polar_steps=5,
                ),
                seed=s,
                save_checkpoint=(s == 101),
                notes="Review #5 C4: exact symmetric wd=0.50, aux_wd=1.0 match for AngularMuown vs C-Muon.",
                dashboard_url=dashboard_url,
            )
        )
    cfgs.append(
        _make_nanda_screen(
            "S3-04_candB_angmuown_pe5_lr0.10_wd0.35_noclip_s101",
            "stage3",
            "1A",
            "CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.35, c_ang=2e-3) + log1p-CE",
            OptimizerConfig(
                name="angular_muown",
                lr=0.10,
                aux_lr=4e-3,
                weight_decay=0.35,
                aux_weight_decay=1.0,
                momentum=0.95,
                angular_c=0.002,
                angular_p=1.0,
                angular_warmup=200,
                polar_method="polar_express",
                polar_steps=5,
            ),
            seed=101,
            notes="Review #5 C2/C4: effective-LR matched AngularMuown check at lr=0.10, wd=0.35.",
            dashboard_url=dashboard_url,
        )
    )

    # --- C4: SOAP upper WD & LR boundary checks ---
    cfgs.extend(
        [
            _make_nanda_screen(
                "S3-04_base_soap_lr3e-3_wd5.0_s101",
                "stage3",
                "1A",
                "SOAP (lr=3e-3, wd=5.0, aux_wd=5.0) + log1p-CE",
                OptimizerConfig(
                    name="soap",
                    lr=3e-3,
                    aux_lr=3e-3,
                    weight_decay=5.0,
                    aux_weight_decay=5.0,
                    beta1=0.9,
                    beta2=0.98,
                ),
                seed=101,
                notes="Review #5 C4: upper WD=5.0 boundary check for Goldilocks SOAP.",
                dashboard_url=dashboard_url,
            ),
            _make_nanda_screen(
                "S3-04_base_soap_lr6e-3_wd3.0_s101",
                "stage3",
                "1A",
                "SOAP (lr=6e-3, wd=3.0, aux_wd=3.0) + log1p-CE",
                OptimizerConfig(
                    name="soap",
                    lr=6e-3,
                    aux_lr=6e-3,
                    weight_decay=3.0,
                    aux_weight_decay=3.0,
                    beta1=0.9,
                    beta2=0.98,
                ),
                seed=101,
                save_checkpoint=True,
                notes="Review #5 C4: higher-LR (6e-3) boundary check for Goldilocks SOAP.",
                dashboard_url=dashboard_url,
            ),
        ]
    )

    # --- M1: Exact paired Go-MUON SVD (lr=0.08, wd=0.25, no-clip) + log1p-CE centered-DFT control ---
    cfgs.append(
        _make_nanda_screen(
            "S3-04_diag_go_muon_svd_log1p_centered_s101",
            "stage3",
            "control",
            "Control: Go-MUON (Exact SVD, no-clip) + log1p-CE (centered DFT)",
            OptimizerConfig(
                name="go_muon",
                lr=0.08,
                aux_lr=4e-3,
                weight_decay=0.25,
                aux_weight_decay=0.8,
                momentum=0.8,
                kfac_refresh_k=4,
                polar_method="svd",
                row_clip_max_norm=None,
            ),
            loss=LossConfig(name="log1p_ce"),
            seed=101,
            search_budget=5_000,
            stability_horizon=5_000,
            mech_eval_every=500,
            notes="Review #5 M1: exact hyperparameter-paired log1p-CE centered-DFT control vs stock_ce Panel C.",
            dashboard_url=dashboard_url,
        )
    )
    return cfgs


def build_stage3c_showdown_configs(dashboard_url: str | None = None) -> list[ExperimentConfig]:
    """Stage 3c (`S3-05`): Final symmetric 3-seed Candidate B showdown (`AngularMuown` vs `C-Muon` vs `Muon lr=0.10`)."""
    cfgs: list[ExperimentConfig] = []
    # Complete 3-seed {101, 102, 103} for AngularMuown (lr=0.10, wd=0.35) which hit 470 steps / 14.83s on s101!
    for s in (102, 103):
        cfgs.append(
            _make_nanda_screen(
                f"S3-05_candB_angmuown_pe5_lr0.10_wd0.35_noclip_s{s}",
                "stage3",
                "1A",
                "CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.35, c_ang=2e-3) + log1p-CE",
                OptimizerConfig(
                    name="angular_muown",
                    lr=0.10,
                    aux_lr=4e-3,
                    weight_decay=0.35,
                    aux_weight_decay=1.0,
                    momentum=0.95,
                    angular_c=0.002,
                    angular_p=1.0,
                    angular_warmup=200,
                    polar_method="polar_express",
                    polar_steps=5,
                ),
                seed=s,
                save_checkpoint=(s == 102),
                notes="Final symmetric 3-seed showdown for AngularMuown (lr=0.10, wd=0.35).",
                dashboard_url=dashboard_url,
            )
        )
    # Test AngularMuown (lr=0.10, wd=0.50) across {101, 102, 103}
    for s in (101, 102, 103):
        cfgs.append(
            _make_nanda_screen(
                f"S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s{s}",
                "stage3",
                "1A",
                "CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.50, c_ang=2e-3) + log1p-CE",
                OptimizerConfig(
                    name="angular_muown",
                    lr=0.10,
                    aux_lr=4e-3,
                    weight_decay=0.50,
                    aux_weight_decay=1.0,
                    momentum=0.95,
                    angular_c=0.002,
                    angular_p=1.0,
                    angular_warmup=200,
                    polar_method="polar_express",
                    polar_steps=5,
                ),
                seed=s,
                save_checkpoint=(s == 101),
                notes="Final symmetric 3-seed showdown for AngularMuown (lr=0.10, wd=0.50).",
                dashboard_url=dashboard_url,
            )
        )
    # Symmetric higher-LR check for C-Muon (lr=0.08, wd=0.50) on s101
    cfgs.append(
        _make_nanda_screen(
            "S3-05_candB_cmuon_pe5_lr0.08_wd0.50_noclip_s101",
            "stage3",
            "1A",
            "CandB-Pool: Unscaled C-Muon (PE5, lr=0.08, wd=0.50, no-clip) + log1p-CE",
            OptimizerConfig(
                name="c_muon",
                lr=0.08,
                aux_lr=4e-3,
                weight_decay=0.50,
                aux_weight_decay=1.0,
                momentum=0.95,
                polar_method="polar_express",
                polar_steps=5,
            ),
            seed=101,
            save_checkpoint=True,
            notes="Symmetric higher-LR check for Unscaled C-Muon (lr=0.08, wd=0.50).",
            dashboard_url=dashboard_url,
        )
    )
    # Complete 3-seed {101, 102, 103} for fastest plain Muon baseline (lr=0.10, wd=0.50: 1,190 on s101)
    for s in (102, 103):
        cfgs.append(
            _make_nanda_screen(
                f"S3-05_base_muon_pe5_lr0.10_wd0.50_noclip_s{s}",
                "stage3",
                "1A",
                "Muon (PE5, lr=0.10, wd=0.50, no-clip) + log1p-CE",
                OptimizerConfig(
                    name="muon",
                    lr=0.10,
                    aux_lr=4e-3,
                    weight_decay=0.50,
                    aux_weight_decay=1.0,
                    momentum=0.95,
                    polar_method="polar_express",
                    polar_steps=5,
                ),
                seed=s,
                notes="Completes 3-seed screening for fastest plain Muon PE5 baseline (lr=0.10, wd=0.50).",
                dashboard_url=dashboard_url,
            )
        )
    return cfgs


STAGE_REGISTRY: dict[str, Callable[[str | None], list[ExperimentConfig]]] = {
    "stage1": build_stage1_configs,
    "stage2a": build_stage2a_configs,
    "stage2b": build_stage2b_configs,
    "stage3_main": build_stage3_main_configs,
    "stage3_refinement": build_stage3_refinement_configs,
    "stage3_baselines": build_stage3_baselines_configs,
    "stage3_track1b": build_stage3_track1b_configs,
    "stage3_3seed": build_stage3_3seed_configs,
    "stage3b_closure": build_stage3b_closure_configs,
    "stage3c_showdown": build_stage3c_showdown_configs,
}


def run_stage(
    stage_name: str,
    dashboard_url: str | None = None,
    only: str | None = None,
    skip_existing: bool = True,
) -> list[dict[str, Any]]:
    """Execute all (or selected) ExperimentConfigs for `stage_name` and print summary table."""
    if stage_name not in STAGE_REGISTRY:
        raise ValueError(f"Unknown stage '{stage_name}'. Registered: {sorted(STAGE_REGISTRY)}")
    configs = STAGE_REGISTRY[stage_name](dashboard_url)
    if only:
        configs = [c for c in configs if only in c.run_id]

    results: list[dict[str, Any]] = []
    for idx, cfg in enumerate(configs, 1):
        out_path = Path(cfg.train.results_dir) / cfg.stage / f"{cfg.run_id}.json"
        if skip_existing and out_path.exists():
            summary = json.loads(out_path.read_text(encoding="utf-8"))
            stab = summary["stability"]
            print(
                f"[{idx}/{len(configs)}] SKIP-EXISTING {cfg.run_id} | "
                f"T_sust99={stab['t_sustained_99']} T_first99={stab['t_first_99']} "
                f"W_sust99={stab['w_sustained_99']} collapses={stab['collapse_count_after_99']}"
            )
            results.append(summary)
            continue

        print(f"[{idx}/{len(configs)}] RUNNING {cfg.run_id} ({cfg.method_label})...", flush=True)
        summary = run_experiment(cfg)
        stab = summary["stability"]
        w_str = f"{stab['w_sustained_99']:.2f}s" if stab["w_sustained_99"] is not None else "DNF"
        print(
            f"[{idx}/{len(configs)}] DONE {cfg.run_id} | "
            f"T_tr99={stab['t_train_99']} T_f99={stab['t_first_99']} "
            f"T_s99={stab['t_sustained_99']} W_s99={w_str} "
            f"collapses={stab['collapse_count_after_99']} ms/step={summary['ms_per_step']:.3f} "
            f"steps={summary['steps_executed']}",
            flush=True,
        )
        results.append(summary)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute a registered FastGrok experimental stage.")
    parser.add_argument("--stage", type=str, required=True, choices=sorted(STAGE_REGISTRY))
    parser.add_argument("--dashboard-url", type=str, default=None)
    parser.add_argument("--only", type=str, default=None, help="Optional substring filter on run_id.")
    parser.add_argument("--no-skip", action="store_true", help="Re-run even if result JSON already exists.")
    args = parser.parse_args()
    run_stage(args.stage, dashboard_url=args.dashboard_url, only=args.only, skip_existing=not args.no_skip)


if __name__ == "__main__":
    main()
