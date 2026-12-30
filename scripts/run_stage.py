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


STAGE_REGISTRY: dict[str, Callable[[str | None], list[ExperimentConfig]]] = {
    "stage1": build_stage1_configs,
    "stage2a": build_stage2a_configs,
    "stage2b": build_stage2b_configs,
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
