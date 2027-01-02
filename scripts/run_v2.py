"""Campaign v2 versioned stage runner with atomic auto-resume and Stage 6 lock-gate enforcement.

Global context:
    Writes strictly under `results/v2/<stage>/`, `checkpoints/v2/<stage>/`, and `logs/v2/`,
    never touching the frozen v1 screening archive (`results/stage1..stage4/`).
    Implements `reports/preregistration-v2.md` and `reports/runs-v2.md`:
      - Periodic atomic crash recovery (`checkpoint_every_steps=1000`, `checkpoint_every_minutes=10.0`)
        with `--auto-resume` seamlessly continuing interrupted runs from `*.resume.pt`.
      - Enforces a hard lock gate on Stage 6 (`v2_s6_*`, confirmatory seeds `{0..19}`):
        requires `reports/v2-lock-manifest.json` committed on a clean git tree.
"""

from __future__ import annotations

import os

# Must be set before torch/cuBLAS initialization so deterministic_algorithms=True works cleanly.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import subprocess
import time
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V2_ROOT = PROJECT_ROOT
LOCK_MANIFEST_PATH = PROJECT_ROOT / "reports" / "v2-lock-manifest.json"


def _v2_train(
    seed: int,
    search_budget: int,
    stability_horizon: int,
    *,
    mech_eval_every: int = 1_000,
    save_checkpoint: bool = False,
    save_milestone_checkpoints: bool = False,
    deterministic_algorithms: bool = True,
    dashboard_url: str | None = None,
    v2_root: Path = DEFAULT_V2_ROOT,
) -> TrainConfig:
    return TrainConfig(
        seed=seed,
        search_budget=search_budget,
        stability_horizon=stability_horizon,
        eval_every_early=10,
        eval_early_until=2_000,
        eval_every_late=50,
        train_drop_trigger_acc=0.99,
        mech_eval_every=mech_eval_every,
        execution_mode="gpu_resident",
        device="cuda",
        save_checkpoint=save_checkpoint,
        checkpoint_every_steps=1_000,
        checkpoint_every_minutes=10.0,
        save_milestone_checkpoints=save_milestone_checkpoints,
        deterministic_algorithms=deterministic_algorithms,
        live_dashboard_url=dashboard_url,
        log_dir=str(v2_root / "logs" / "v2"),
        results_dir=str(v2_root / "results" / "v2"),
        checkpoint_dir=str(v2_root / "checkpoints" / "v2"),
    )


def _nanda_cfg(
    run_id: str,
    stage: str,
    track: str,
    label: str,
    opt: OptimizerConfig,
    *,
    seed: int,
    search_budget: int = 10_000,
    stability_horizon: int = 5_000,
    loss: LossConfig | None = None,
    task_name: str = "mod_add_nanda",
    split_mode: str = "ordered",
    train_fraction: float = 0.30,
    model_overrides: dict[str, Any] | None = None,
    mech_eval_every: int = 1_000,
    save_checkpoint: bool = False,
    save_milestone_checkpoints: bool = False,
    deterministic_algorithms: bool = True,
    notes: str = "",
    dashboard_url: str | None = None,
    v2_root: Path = DEFAULT_V2_ROOT,
) -> ExperimentConfig:
    m_kw: dict[str, Any] = dict(name="nanda_1l", d_model=128, num_heads=4, num_layers=1, d_mlp=512, mlp_bias=False)
    if model_overrides:
        m_kw.update(model_overrides)
    return ExperimentConfig(
        run_id=run_id,
        stage=stage,
        track=track,  # type: ignore[arg-type]
        method_label=label,
        notes=notes,
        task=TaskConfig(
            name=task_name,  # type: ignore[arg-type]
            modulus=113,
            train_fraction=train_fraction,
            split_seed=seed,
            batch_size=None,
            split_mode=split_mode,  # type: ignore[arg-type]
        ),
        model=ModelConfig(**m_kw),
        loss=loss or LossConfig(name="log1p_ce"),
        optimizer=opt,
        train=_v2_train(
            seed,
            search_budget,
            stability_horizon,
            mech_eval_every=mech_eval_every,
            save_checkpoint=save_checkpoint,
            save_milestone_checkpoints=save_milestone_checkpoints,
            deterministic_algorithms=deterministic_algorithms,
            dashboard_url=dashboard_url,
            v2_root=v2_root,
        ),
    )


def _power_cfg(
    run_id: str,
    stage: str,
    track: str,
    label: str,
    opt: OptimizerConfig,
    *,
    seed: int,
    task_name: str = "mod_add_power",
    modulus: int = 97,
    train_fraction: float = 0.50,
    batch_size: int | None = 512,
    power_architecture: str = "grokfast",
    search_budget: int = 6_000,
    stability_horizon: int = 5_000,
    loss: LossConfig | None = None,
    model_overrides: dict[str, Any] | None = None,
    mech_eval_every: int = 1_000,
    save_checkpoint: bool = False,
    notes: str = "",
    dashboard_url: str | None = None,
    v2_root: Path = DEFAULT_V2_ROOT,
) -> ExperimentConfig:
    m_kw: dict[str, Any] = dict(
        name="power_2l",
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_mlp=512,
        power_architecture=power_architecture,
    )
    if model_overrides:
        m_kw.update(model_overrides)
    return ExperimentConfig(
        run_id=run_id,
        stage=stage,
        track=track,  # type: ignore[arg-type]
        method_label=label,
        notes=notes,
        task=TaskConfig(
            name=task_name,  # type: ignore[arg-type]
            modulus=modulus,
            train_fraction=train_fraction,
            split_seed=seed,
            batch_size=batch_size,
            drop_last=False,
            power_exact_vocab_logits=True,
        ),
        model=ModelConfig(**m_kw),
        loss=loss or LossConfig(name="log1p_ce"),
        optimizer=opt,
        train=_v2_train(
            seed,
            search_budget,
            stability_horizon,
            mech_eval_every=mech_eval_every,
            save_checkpoint=save_checkpoint,
            dashboard_url=dashboard_url,
            v2_root=v2_root,
        ),
    )


# ---------------------------------------------------------------------------
# Stage 4R: Diagnostic Closure + Symmetric v2 Re-Screening on seeds {101, 102, 103}
# ---------------------------------------------------------------------------


def build_v2_s4r_diag(dashboard_url: str | None = None, v2_root: Path = DEFAULT_V2_ROOT) -> list[ExperimentConfig]:
    """Diagnose the historical seed-101 Go-MUON SVD stock_ce disagreement (3 default + 2 deterministic)."""
    opt = OptimizerConfig(
        name="go_muon", lr=0.08, aux_lr=4e-3, weight_decay=0.25, aux_weight_decay=0.8,
        momentum=0.8, warmup_steps=10, polar_method="svd", kfac_refresh_k=4,
        row_clip_max_norm=None,
    )
    cfgs = []
    for rep in (1, 2, 3):
        cfgs.append(
            _nanda_cfg(
                f"V2-S4R-DIAG_go_muon_svd_stockce_default_rep{rep}_s101",
                "v2_s4r_diag", "control",
                f"Diag: Go-MUON SVD + stock_ce (default CUDA, rep {rep})",
                opt, seed=101, search_budget=5_000, stability_horizon=5_000,
                loss=LossConfig(name="stock_ce"), deterministic_algorithms=False,
                notes="Tests CUDA cuBLAS/cuSOLVER nondeterminism behind historical S2-02 vs S3-00 disagreement.",
                dashboard_url=dashboard_url, v2_root=v2_root,
            )
        )
    for rep in (1, 2):
        cfgs.append(
            _nanda_cfg(
                f"V2-S4R-DIAG_go_muon_svd_stockce_det_rep{rep}_s101",
                "v2_s4r_diag", "control",
                f"Diag: Go-MUON SVD + stock_ce (deterministic CUDA, rep {rep})",
                opt, seed=101, search_budget=5_000, stability_horizon=5_000,
                loss=LossConfig(name="stock_ce"), deterministic_algorithms=True,
                notes="Deterministic CUDA control for historical S2-02 vs S3-00 disagreement.",
                dashboard_url=dashboard_url, v2_root=v2_root,
            )
        )
    return cfgs


def build_v2_s4r_nanda(dashboard_url: str | None = None, v2_root: Path = DEFAULT_V2_ROOT) -> list[ExperimentConfig]:
    """Symmetric 3-seed {101, 102, 103} v2 screening on Nanda 1L (30% FB) under frozen v2 monitor."""
    specs: list[tuple[str, str, OptimizerConfig]] = [
        ("candA_gomuon_pe5_clip4", "CandA: Go-MUON (PE5, lr=0.04, wd=0.25) + RowClip(4.0)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, aux_weight_decay=0.8, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=5, row_clip_max_norm=4.0)),
        ("candA_gomuon_pe5_noclip", "CandA-NoClip: Go-MUON (PE5, lr=0.04, wd=0.25, no-clip)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, aux_weight_decay=0.8, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=5, row_clip_max_norm=None)),
        ("candB_angmuown_noclip", "CandB: AngularMuown (PE5, lr=0.10, wd=0.50, c=2e-3, no-clip)",
         OptimizerConfig(name="angular_muown", lr=0.10, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, momentum=0.95, angular_c=2e-3, polar_method="polar_express", polar_steps=5, row_clip_max_norm=None)),
        ("candB_angmuown_clip4", "CandB-Clip: AngularMuown (PE5, lr=0.10, wd=0.50, c=2e-3) + RowClip(4.0)",
         OptimizerConfig(name="angular_muown", lr=0.10, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, momentum=0.95, angular_c=2e-3, polar_method="polar_express", polar_steps=5, row_clip_max_norm=4.0)),
        ("base_muon_pe5_lr010_wd050", "Base: Muon (PE5, lr=0.10, wd=0.50)",
         OptimizerConfig(name="muon", lr=0.10, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, momentum=0.95, polar_method="polar_express", polar_steps=5)),
        ("base_cmuon_pe5_lr006_wd050", "Base: C-Muon (PE5, lr=0.06, wd=0.50, active_frac)",
         OptimizerConfig(name="c_muon", lr=0.06, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, momentum=0.95, polar_method="polar_express", polar_steps=5)),
        ("base_soap_lr3e3_wd30", "Base: SOAP (lr=3e-3, wd=3.0)",
         OptimizerConfig(name="soap", lr=3e-3, aux_lr=3e-3, weight_decay=3.0, aux_weight_decay=3.0)),
        ("base_soap_lr6e3_wd30", "Base: SOAP (lr=6e-3, aux_lr=6e-3, wd=3.0)",
         OptimizerConfig(name="soap", lr=6e-3, aux_lr=6e-3, weight_decay=3.0, aux_weight_decay=3.0)),
        ("base_gomuon_svd_noclip", "Base: Go-MUON (Exact SVD, lr=0.04, wd=0.25, no-clip)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, aux_weight_decay=0.8, momentum=0.8, kfac_refresh_k=4, polar_method="svd", row_clip_max_norm=None)),
        ("base_lean5_lr004_wd020", "Base: Lean5 (NS5 unit scale, lr=0.04, wd=0.20)",
         OptimizerConfig(name="lean5", lr=0.04, aux_lr=4e-3, weight_decay=0.20, aux_weight_decay=0.8, momentum=0.95, polar_method="ns5", polar_steps=5, spectral_scale=False)),
        ("base_lion_rowclip_c4_lr1e3_wd10", "Base: Lion + RowClip(4.0) (lr=1e-3, wd=1.0)",
         OptimizerConfig(name="lion", lr=1e-3, weight_decay=1.0, beta1=0.9, beta2=0.97, row_clip_max_norm=4.0)),
        ("base_adamw_rowclip_lr3e3_wd20", "Base: AdamW + RowClip(4.0) (lr=3e-3, wd=2.0)",
         OptimizerConfig(name="adamw", lr=3e-3, weight_decay=2.0, row_clip_max_norm=4.0)),
        ("base_adamw_lr2e3_wd30", "Base: AdamW (lr=2e-3, wd=3.0)",
         OptimizerConfig(name="adamw", lr=2e-3, weight_decay=3.0)),
    ]
    cfgs = []
    for seed in (101, 102, 103):
        for slug, label, opt in specs:
            cfgs.append(
                _nanda_cfg(
                    f"V2-S4R-N1L_{slug}_s{seed}",
                    "v2_s4r_nanda", "1A", label, opt,
                    seed=seed, search_budget=10_000, stability_horizon=5_000,
                    save_checkpoint=(seed == 101 and slug in ("candA_gomuon_pe5_clip4", "candB_angmuown_noclip", "base_muon_pe5_lr010_wd050")),
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    return cfgs


def build_v2_s4r_power(dashboard_url: str | None = None, v2_root: Path = DEFAULT_V2_ROOT) -> list[ExperimentConfig]:
    """Symmetric 3-seed {101, 102, 103} v2 screening on upstream `grokfast` 2L block across 50% BS512, 30% BS512, and 50% FB."""
    specs: list[tuple[str, str, OptimizerConfig]] = [
        ("candA_gomuon_pe5_clip175", "CandA: Go-MUON (PE5, lr=0.04, wd=0.25) + RowClip(1.75)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=1e-3, weight_decay=0.25, aux_weight_decay=0.5, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=5, row_clip_max_norm=1.75)),
        ("candA_gomuon_pe5_noclip", "CandA-NoClip: Go-MUON (PE5, lr=0.04, wd=0.25, no-clip)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=1e-3, weight_decay=0.25, aux_weight_decay=0.5, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=5, row_clip_max_norm=None)),
        ("candB_angmuown_noclip", "CandB: AngularMuown (PE5, lr=0.06, wd=0.10, no-clip)",
         OptimizerConfig(name="angular_muown", lr=0.06, aux_lr=1e-3, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, angular_c=1e-3, polar_method="polar_express", polar_steps=5, row_clip_max_norm=None)),
        ("candB_angmuown_clip175", "CandB-Clip: AngularMuown (PE5, lr=0.06, wd=0.10) + RowClip(1.75)",
         OptimizerConfig(name="angular_muown", lr=0.06, aux_lr=1e-3, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, angular_c=1e-3, polar_method="polar_express", polar_steps=5, row_clip_max_norm=1.75)),
        ("base_muon_pe5_lr003_wd010", "Base: Muon (PE5, lr=0.03, wd=0.10)",
         OptimizerConfig(name="muon", lr=0.03, aux_lr=1e-3, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, polar_method="polar_express", polar_steps=5)),
        ("base_muon_pe5_lr006_wd010", "Base: Muon (PE5, lr=0.06, wd=0.10)",
         OptimizerConfig(name="muon", lr=0.06, aux_lr=1e-3, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, polar_method="polar_express", polar_steps=5)),
        ("base_cmuon_pe5_lr003_wd010", "CandB-Pool: C-Muon (PE5, lr=0.03, wd=0.10, active_frac)",
         OptimizerConfig(name="c_muon", lr=0.03, aux_lr=1e-3, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, polar_method="polar_express", polar_steps=5)),
        ("base_soap_lr3e3_wd10", "Base: SOAP (lr=3e-3, aux_lr=3e-3, wd=1.0)",
         OptimizerConfig(name="soap", lr=3e-3, aux_lr=3e-3, weight_decay=1.0, aux_weight_decay=1.0)),
        ("base_lion_clip175", "Base: Lion + RowClip(1.75) (lr=1e-3, wd=0.0)",
         OptimizerConfig(name="lion", lr=1e-3, weight_decay=0.0, beta1=0.9, beta2=0.97, row_clip_max_norm=1.75)),
        ("base_adamw_lr1e3_wd10", "Base: AdamW (lr=1e-3, wd=1.0)",
         OptimizerConfig(name="adamw", lr=1e-3, weight_decay=1.0)),
    ]
    cfgs = []
    # Regime 1: Power 2L (grokfast) 50% BS=512 (10 configs x 3 seeds = 30 runs)
    for seed in (101, 102, 103):
        for slug, label, opt in specs:
            cfgs.append(
                _power_cfg(
                    f"V2-S4R-P2L50_{slug}_s{seed}",
                    "v2_s4r_power", "1A", f"Power2L(grokfast) 50% BS512: {label}", opt,
                    seed=seed, train_fraction=0.50, batch_size=512,
                    search_budget=6_000, stability_horizon=5_000,
                    save_checkpoint=(seed == 101 and slug in ("candA_gomuon_pe5_clip175", "candB_angmuown_noclip", "base_muon_pe5_lr003_wd010")),
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    # Regime 2: Power 2L (grokfast) 30% BS=512 (top 6 configs x 3 seeds = 18 runs)
    top6 = [
        s for s in specs
        if s[0] in ("candA_gomuon_pe5_clip175", "candB_angmuown_noclip", "candB_angmuown_clip175", "base_muon_pe5_lr003_wd010", "base_lion_clip175", "base_adamw_lr1e3_wd10")
    ]
    for seed in (101, 102, 103):
        for slug, label, opt in top6:
            cfgs.append(
                _power_cfg(
                    f"V2-S4R-P2L30_{slug}_s{seed}",
                    "v2_s4r_power", "1A", f"Power2L(grokfast) 30% BS512: {label}", opt,
                    seed=seed, train_fraction=0.30, batch_size=512,
                    search_budget=10_000, stability_horizon=5_000,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    # Regime 3: Power 2L (grokfast) 50% Full-Batch (CandA, CandB, Muon, AdamW x 3 seeds = 12 runs)
    fb_specs = [
        s for s in specs
        if s[0] in ("candA_gomuon_pe5_clip175", "candB_angmuown_noclip", "base_muon_pe5_lr003_wd010", "base_adamw_lr1e3_wd10")
    ]
    for seed in (101, 102, 103):
        for slug, label, opt in fb_specs:
            cfgs.append(
                _power_cfg(
                    f"V2-S4R-P2L50FB_{slug}_s{seed}",
                    "v2_s4r_power", "1A", f"Power2L(grokfast) 50% FB: {label}", opt,
                    seed=seed, train_fraction=0.50, batch_size=None,
                    search_budget=6_000, stability_horizon=5_000,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    return cfgs


def build_v2_s4r_noncomm(dashboard_url: str | None = None, v2_root: Path = DEFAULT_V2_ROOT) -> list[ExperimentConfig]:
    """Screen Goldilocks AdamW + CandA/CandB/Muon on S5 (non-abelian) & mod_div (order-sensitive) on {101..103}."""
    opts: list[tuple[str, str, OptimizerConfig]] = [
        ("candA_gomuon_clip175", "CandA: Go-MUON (PE5, lr=0.04, wd=0.25) + RowClip(1.75)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=1e-3, weight_decay=0.25, aux_weight_decay=0.5, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=5, row_clip_max_norm=1.75)),
        ("candB_angmuown_noclip", "CandB: AngularMuown (PE5, lr=0.06, wd=0.10)",
         OptimizerConfig(name="angular_muown", lr=0.06, aux_lr=1e-3, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, angular_c=1e-3, polar_method="polar_express", polar_steps=5)),
        ("base_muon_lr003_wd010", "Base: Muon (PE5, lr=0.03, wd=0.10)",
         OptimizerConfig(name="muon", lr=0.03, aux_lr=1e-3, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, polar_method="polar_express", polar_steps=5)),
        ("base_adamw_lr1e3_wd10", "Base: AdamW (lr=1e-3, wd=1.0)",
         OptimizerConfig(name="adamw", lr=1e-3, weight_decay=1.0)),
        ("base_adamw_lr3e3_wd10", "Base: AdamW (lr=3e-3, wd=1.0)",
         OptimizerConfig(name="adamw", lr=3e-3, weight_decay=1.0)),
        ("base_adamw_lr1e3_wd30", "Base: AdamW (lr=1e-3, wd=3.0)",
         OptimizerConfig(name="adamw", lr=1e-3, weight_decay=3.0)),
    ]
    cfgs = []
    for seed in (101, 102, 103):
        for slug, label, opt in opts:
            cfgs.append(
                _power_cfg(
                    f"V2-S4R-MODDIV_{slug}_s{seed}",
                    "v2_s4r_noncomm", "1A", f"ModDiv97(grokfast): {label}", opt,
                    seed=seed, task_name="mod_div_power", modulus=97, train_fraction=0.50, batch_size=512,
                    search_budget=10_000, stability_horizon=5_000,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
            cfgs.append(
                _power_cfg(
                    f"V2-S4R-S5_{slug}_s{seed}",
                    "v2_s4r_noncomm", "1A", f"S5(grokfast): {label}", opt,
                    seed=seed, task_name="s5_power", modulus=120, train_fraction=0.50, batch_size=960,
                    search_budget=15_000, stability_horizon=5_000,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    return cfgs


# ---------------------------------------------------------------------------
# Stage 5: Readout Stability (v2_s5_00) + Causal Ablations (H6) + PE Sweep (H3a)
# ---------------------------------------------------------------------------


def build_v2_s5_00_readout(dashboard_url: str | None = None, v2_root: Path = DEFAULT_V2_ROOT) -> list[ExperimentConfig]:
    """Close Review #3 Gaps 1-3 on seeds {101, 102, 103} prior to Stage 5 ablations & Stage 6 lock.

    Global context:
        Stage 4R (`v2_s4r_power` + `v2_s4r_noncomm`) revealed that under the upstream `grokfast` 2L block
        (`LN(x) + A(LN(x))`), AdamW at `lr in {1e-3, 3e-3}, wd=1.0` and `Go-MUON`/`AngularMuown` with
        `aux_lr=1e-3` undergo severe readout/LayerNorm slingshots even though frozen-feature float64
        linear probes stay 95%-100% accurate during collapse. This targeted 42-run stage tests:
          1. Gap 1: Lower-LR (`3e-4, wd=1.0`) and lower-WD (`1e-3, wd=0.3`) Goldilocks AdamW comparators.
          2. Gap 2: Causal readout-branch intervention (`aux_lr: 1e-3 -> 3e-4`) on `AngularMuown` and
             `Go-MUON` (at both matched `lr=0.04` and moderated `lr=0.02`).
          3. Gap 3: Missing `Muon (PE5, lr=0.06, wd=0.10)` comparator on `P2L30`.
    """
    cfgs: list[ExperimentConfig] = []

    # 1. Power 2L (grokfast) 50% BS=512 (5 configs x 3 seeds = 15 runs; matched 6k+5k budget to Stage 4R)
    p50_opts: list[tuple[str, str, OptimizerConfig]] = [
        ("angmuown_auxlr3e4", "Readout-Test: AngularMuown (PE5, lr=0.06, aux_lr=3e-4, wd=0.10)",
         OptimizerConfig(name="angular_muown", lr=0.06, aux_lr=3e-4, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, angular_c=1e-3, polar_method="polar_express", polar_steps=5)),
        ("gomuon_lr004_auxlr3e4_clip175", "Readout-Test: Go-MUON (PE5, lr=0.04, aux_lr=3e-4, wd=0.25) + RowClip(1.75)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=3e-4, weight_decay=0.25, aux_weight_decay=0.5, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=5, row_clip_max_norm=1.75)),
        ("gomuon_lr002_auxlr3e4_clip175", "Readout-Test: Go-MUON (PE5, lr=0.02, aux_lr=3e-4, wd=0.25) + RowClip(1.75)",
         OptimizerConfig(name="go_muon", lr=0.02, aux_lr=3e-4, weight_decay=0.25, aux_weight_decay=0.5, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=5, row_clip_max_norm=1.75)),
        ("adamw_lr3e4_wd10", "Goldilocks: AdamW (lr=3e-4, wd=1.0)",
         OptimizerConfig(name="adamw", lr=3e-4, weight_decay=1.0)),
        ("adamw_lr1e3_wd03", "Goldilocks: AdamW (lr=1e-3, wd=0.3)",
         OptimizerConfig(name="adamw", lr=1e-3, weight_decay=0.3)),
    ]
    for seed in (101, 102, 103):
        for slug, label, opt in p50_opts:
            cfgs.append(
                _power_cfg(
                    f"V2-S5-00-P2L50_{slug}_s{seed}",
                    "v2_s5_00_readout", "control", f"P2L50(grokfast): {label}", opt,
                    seed=seed, train_fraction=0.50, batch_size=512, power_architecture="grokfast",
                    search_budget=6_000, stability_horizon=5_000,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )

    # 2. Power 2L (grokfast) 30% BS=512 (3 configs x 3 seeds = 9 runs; matched 10k+5k budget to Stage 4R)
    p30_opts: list[tuple[str, str, OptimizerConfig]] = [
        ("muon_lr006_wd010", "Gap3-Comp: Muon (PE5, lr=0.06, aux_lr=1e-3, wd=0.10)",
         OptimizerConfig(name="muon", lr=0.06, aux_lr=1e-3, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, polar_method="polar_express", polar_steps=5)),
        ("angmuown_auxlr3e4", "Readout-Test: AngularMuown (PE5, lr=0.06, aux_lr=3e-4, wd=0.10)",
         OptimizerConfig(name="angular_muown", lr=0.06, aux_lr=3e-4, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, angular_c=1e-3, polar_method="polar_express", polar_steps=5)),
        ("adamw_lr3e4_wd10", "Goldilocks: AdamW (lr=3e-4, wd=1.0)",
         OptimizerConfig(name="adamw", lr=3e-4, weight_decay=1.0)),
    ]
    for seed in (101, 102, 103):
        for slug, label, opt in p30_opts:
            cfgs.append(
                _power_cfg(
                    f"V2-S5-00-P2L30_{slug}_s{seed}",
                    "v2_s5_00_readout", "control", f"P2L30(grokfast): {label}", opt,
                    seed=seed, train_fraction=0.30, batch_size=512, power_architecture="grokfast",
                    search_budget=10_000, stability_horizon=5_000,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )

    # 3. ModDiv97 & S5 (grokfast) readout intervention + Goldilocks AdamW (3 configs x 2 tasks x 3 seeds = 18 runs)
    noncomm_opts: list[tuple[str, str, OptimizerConfig]] = [
        ("angmuown_auxlr3e4", "Readout-Test: AngularMuown (PE5, lr=0.06, aux_lr=3e-4, wd=0.10)",
         OptimizerConfig(name="angular_muown", lr=0.06, aux_lr=3e-4, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, angular_c=1e-3, polar_method="polar_express", polar_steps=5)),
        ("adamw_lr3e4_wd10", "Goldilocks: AdamW (lr=3e-4, wd=1.0)",
         OptimizerConfig(name="adamw", lr=3e-4, weight_decay=1.0)),
        ("adamw_lr1e3_wd03", "Goldilocks: AdamW (lr=1e-3, wd=0.3)",
         OptimizerConfig(name="adamw", lr=1e-3, weight_decay=0.3)),
    ]
    for seed in (101, 102, 103):
        for slug, label, opt in noncomm_opts:
            cfgs.append(
                _power_cfg(
                    f"V2-S5-00-MODDIV_{slug}_s{seed}",
                    "v2_s5_00_readout", "control", f"ModDiv97(grokfast): {label}", opt,
                    seed=seed, task_name="mod_div_power", modulus=97, train_fraction=0.50, batch_size=512,
                    power_architecture="grokfast", search_budget=10_000, stability_horizon=5_000,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
            cfgs.append(
                _power_cfg(
                    f"V2-S5-00-S5_{slug}_s{seed}",
                    "v2_s5_00_readout", "control", f"S5(grokfast): {label}", opt,
                    seed=seed, task_name="s5_power", modulus=120, train_fraction=0.50, batch_size=960,
                    power_architecture="grokfast", search_budget=15_000, stability_horizon=5_000,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    return cfgs


def build_v2_s5_01_ablations(dashboard_url: str | None = None, v2_root: Path = DEFAULT_V2_ROOT) -> list[ExperimentConfig]:
    """Paired single-factor causal ablations on seeds {101..105} (H6)."""
    nanda_arms: list[tuple[str, str, OptimizerConfig]] = [
        # Candidate A (Go-MUON) matched single-factor ablations
        ("A1_gomuon_pe5_clip4", "Abl-A1: Go-MUON (PE5, pre_norm=True) + RowClip(4.0)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, aux_weight_decay=0.8, momentum=0.8, kfac_refresh_k=4, kfac_pre_normalize_b=True, polar_method="polar_express", polar_steps=5, row_clip_max_norm=4.0)),
        ("A2_gomuon_pe5_noclip", "Abl-A2: Go-MUON (PE5, pre_norm=True, matched WD, no-clip)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, aux_weight_decay=0.8, momentum=0.8, kfac_refresh_k=4, kfac_pre_normalize_b=True, polar_method="polar_express", polar_steps=5, row_clip_max_norm=None)),
        ("A3_gomuon_svd_clip4", "Abl-A3: Go-MUON (Exact SVD, pre_norm=True) + RowClip(4.0)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, aux_weight_decay=0.8, momentum=0.8, kfac_refresh_k=4, kfac_pre_normalize_b=True, polar_method="svd", row_clip_max_norm=4.0)),
        ("A4_gomuon_che_trace_b", "Abl-A4: Go-MUON (PE5, Che trace-preserving B_bar) + RowClip(4.0)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, aux_weight_decay=0.8, momentum=0.8, kfac_refresh_k=4, kfac_pre_normalize_b=False, polar_method="polar_express", polar_steps=5, row_clip_max_norm=4.0)),
        ("A5_gomuon_orthograd_iface", "Abl-A5: Go-MUON (PE5) + RowClip(4.0) + OrthoGrad Interface",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, aux_weight_decay=0.8, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=5, row_clip_max_norm=4.0, use_orthograd_interface=True)),
        # Candidate B (AngularMuown) matched single-factor & shrinkage-confound ablations
        ("B1_angmuown_full_noclip", "Abl-B1: AngularMuown (lr=0.10, wd=0.50, c=2e-3, no-clip)",
         OptimizerConfig(name="angular_muown", lr=0.10, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, momentum=0.95, angular_c=2e-3, polar_method="polar_express", polar_steps=5, row_clip_max_norm=None)),
        ("B2_angmuown_clip4", "Abl-B2: AngularMuown (matched lr/wd, c=2e-3) + RowClip(4.0)",
         OptimizerConfig(name="angular_muown", lr=0.10, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, momentum=0.95, angular_c=2e-3, polar_method="polar_express", polar_steps=5, row_clip_max_norm=4.0)),
        ("B3_angmuown_no_schedule", "Abl-B3: AngularMuown (angular_c=0.0, oblique manifold only)",
         OptimizerConfig(name="angular_muown", lr=0.10, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, momentum=0.95, angular_c=0.0, polar_method="polar_express", polar_steps=5, row_clip_max_norm=None)),
        ("B4_muon_shrinkage_matched", "Abl-B4: Muon shrinkage-matched to AngularMuown (lr=0.10, wd=0.02 => lr*wd=0.002)",
         OptimizerConfig(name="muon", lr=0.10, aux_lr=4e-3, weight_decay=0.02, aux_weight_decay=0.8, momentum=0.95, polar_method="polar_express", polar_steps=5)),
        ("B5_angmuown_muon_shrinkage", "Abl-B5: AngularMuown shrinkage-matched to Muon (aux_lr*rwd=0.05 => rwd=12.5)",
         OptimizerConfig(name="angular_muown", lr=0.10, aux_lr=4e-3, weight_decay=0.50, angular_radial_wd=12.5, aux_weight_decay=0.8, momentum=0.95, angular_c=2e-3, polar_method="polar_express", polar_steps=5)),
        ("B6_angmuown_radial_warmup", "Abl-B6: AngularMuown with radial LR warmup enabled",
         OptimizerConfig(name="angular_muown", lr=0.10, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, momentum=0.95, angular_c=2e-3, angular_warmup_radial=True, polar_method="polar_express", polar_steps=5)),
        # C-Muon norm-boost isolation ablations
        ("C1_cmuon_active_frac", "Abl-C1: C-Muon (cautious_rescale='active_frac')",
         OptimizerConfig(name="c_muon", lr=0.06, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, momentum=0.95, polar_method="polar_express", polar_steps=5, cautious_rescale="active_frac")),
        ("C2_cmuon_frobenius_match", "Abl-C2: C-Muon (cautious_rescale='frobenius_match')",
         OptimizerConfig(name="c_muon", lr=0.06, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, momentum=0.95, polar_method="polar_express", polar_steps=5, cautious_rescale="frobenius_match")),
        ("C3_cmuon_none", "Abl-C3: C-Muon (cautious_rescale='none', pure sign mask)",
         OptimizerConfig(name="c_muon", lr=0.06, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, momentum=0.95, polar_method="polar_express", polar_steps=5, cautious_rescale="none")),
        # Haar-uniform random orthogonal negative control
        ("D1_random_ortho_haar", "Abl-D1: Haar-uniform Random Orthogonal Control (Mezzadri QR)",
         OptimizerConfig(name="random_ortho", lr=0.10, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, haar_correct=True)),
    ]
    cfgs = []
    for seed in (101, 102, 103, 104, 105):
        for slug, label, opt in nanda_arms:
            cfgs.append(
                _nanda_cfg(
                    f"V2-S5-01-N1L_{slug}_s{seed}",
                    "v2_s5_01_ablations", "ablation", label, opt,
                    seed=seed, search_budget=10_000, stability_horizon=10_000,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    # Power 2L (grokfast) 50% matched single-factor clipping & schedule ablations on {101..105}
    p2l_arms: list[tuple[str, str, OptimizerConfig]] = [
        ("A1_gomuon_clip175", "P2L Abl-A1: Go-MUON (PE5, lr=0.04, wd=0.25) + RowClip(1.75)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=1e-3, weight_decay=0.25, aux_weight_decay=0.5, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=5, row_clip_max_norm=1.75)),
        ("A2_gomuon_noclip", "P2L Abl-A2: Go-MUON (PE5, matched lr/wd, no-clip)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=1e-3, weight_decay=0.25, aux_weight_decay=0.5, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=5, row_clip_max_norm=None)),
        ("A4_gomuon_che_trace_b", "P2L Abl-A4: Go-MUON (PE5, Che trace-preserving B_bar) + RowClip(1.75)",
         OptimizerConfig(name="go_muon", lr=0.04, aux_lr=1e-3, weight_decay=0.25, aux_weight_decay=0.5, momentum=0.8, kfac_refresh_k=4, kfac_pre_normalize_b=False, polar_method="polar_express", polar_steps=5, row_clip_max_norm=1.75)),
        ("B1_angmuown_noclip", "P2L Abl-B1: AngularMuown (PE5, lr=0.06, wd=0.10, c=1e-3, no-clip)",
         OptimizerConfig(name="angular_muown", lr=0.06, aux_lr=1e-3, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, angular_c=1e-3, polar_method="polar_express", polar_steps=5, row_clip_max_norm=None)),
        ("B2_angmuown_clip175", "P2L Abl-B2: AngularMuown (PE5, matched lr/wd, c=1e-3) + RowClip(1.75)",
         OptimizerConfig(name="angular_muown", lr=0.06, aux_lr=1e-3, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, angular_c=1e-3, polar_method="polar_express", polar_steps=5, row_clip_max_norm=1.75)),
        ("B3_angmuown_no_schedule", "P2L Abl-B3: AngularMuown (angular_c=0.0, oblique manifold only)",
         OptimizerConfig(name="angular_muown", lr=0.06, aux_lr=1e-3, weight_decay=0.10, aux_weight_decay=0.5, momentum=0.95, angular_c=0.0, polar_method="polar_express", polar_steps=5, row_clip_max_norm=None)),
    ]
    for seed in (101, 102, 103, 104, 105):
        for slug, label, opt in p2l_arms:
            cfgs.append(
                _power_cfg(
                    f"V2-S5-01-P2L50_{slug}_s{seed}",
                    "v2_s5_01_ablations", "ablation", label, opt,
                    seed=seed, train_fraction=0.50, batch_size=512, power_architecture="grokfast",
                    search_budget=6_000, stability_horizon=10_000,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    # Clean Track 2B two-table embedding scaling check (scale_readout_with_embeddings=False vs True on {101..103}).
    for seed in (101, 102, 103):
        for scale_readout in (False, True):
            tag = "3mat_hist" if scale_readout else "2table_hampton"
            for slug, opt in (
                ("angmuown", OptimizerConfig(name="angular_muown", lr=0.10, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, momentum=0.95, angular_c=2e-3, polar_method="polar_express", polar_steps=5)),
                ("muon", OptimizerConfig(name="muon", lr=0.10, aux_lr=4e-3, weight_decay=0.50, aux_weight_decay=0.8, momentum=0.95, polar_method="polar_express", polar_steps=5)),
            ):
                cfgs.append(
                    _nanda_cfg(
                        f"V2-S5-01-T2B_{tag}_{slug}_s{seed}",
                        "v2_s5_01_ablations", "2",
                        f"Track 2B ({tag}): {slug} + 1/16 embed + norm readout",
                        opt, seed=seed, search_budget=6_000, stability_horizon=5_000,
                        model_overrides={
                            "init_embed_scale": 1.0 / 16.0,
                            "normalized_readout": True,
                            "scale_readout_with_embeddings": scale_readout,
                        },
                        dashboard_url=dashboard_url, v2_root=v2_root,
                    )
                )
    return cfgs


def build_v2_s5_02_pe_sweep(dashboard_url: str | None = None, v2_root: Path = DEFAULT_V2_ROOT) -> list[ExperimentConfig]:
    """H3a accuracy-vs-speed sweep over Polar Express steps {1, 2, 3, 5} vs exact SVD on {101..105}."""
    cfgs = []
    for seed in (101, 102, 103, 104, 105):
        for method, p_steps, slug in (
            ("svd", 5, "svd"),
            ("polar_express", 5, "pe5"),
            ("polar_express", 3, "pe3"),
            ("polar_express", 2, "pe2"),
            ("polar_express", 1, "pe1"),
        ):
            opt = OptimizerConfig(
                name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, aux_weight_decay=0.8,
                momentum=0.8, kfac_refresh_k=4, polar_method=method, polar_steps=p_steps,  # type: ignore[arg-type]
                row_clip_max_norm=4.0,
            )
            cfgs.append(
                _nanda_cfg(
                    f"V2-S5-02-H3A_gomuon_{slug}_s{seed}",
                    "v2_s5_02_pe_sweep", "ablation",
                    f"H3a Sweep: Go-MUON ({slug}) + RowClip(4.0)",
                    opt, seed=seed, search_budget=10_000, stability_horizon=10_000,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    return cfgs


# ---------------------------------------------------------------------------
# Stage 6: Locked Confirmatory Runs on Fresh Untouched Seeds {0..19}
# ---------------------------------------------------------------------------


def _load_lock_manifest(manifest_path: Path = LOCK_MANIFEST_PATH) -> dict[str, Any]:
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Stage 6 requires a committed pre-confirmation lock manifest at {manifest_path}. "
            "Complete Stage 4R and Stage 5 first and lock configurations before touching seeds 0..19."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _opt_from_manifest(d: dict[str, Any]) -> OptimizerConfig:
    return OptimizerConfig(**d)


def build_v2_s6_01_nanda(
    dashboard_url: str | None = None,
    v2_root: Path = DEFAULT_V2_ROOT,
    manifest_path: Path = LOCK_MANIFEST_PATH,
) -> list[ExperimentConfig]:
    """Build Stage 6-01 (Nanda 1L confirmation N=20 + H2 2x2 + 50k stress + H4 milestones + unordered split)."""
    m = _load_lock_manifest(manifest_path)
    n1 = m["nanda_1l"]
    cand_a = _opt_from_manifest(n1["cand_a"])
    cand_b = _opt_from_manifest(n1["cand_b"])
    fast_base = _opt_from_manifest(n1["fastest_baseline"])
    muon_ref = _opt_from_manifest(n1["muon_ref"])
    adamw_ref = _opt_from_manifest(n1["adamw_ref"])
    sb = int(n1.get("search_budget", 15_000))
    hm = int(n1.get("stability_horizon", 10_000))

    cfgs: list[ExperimentConfig] = []
    # 1. Primary H1 confirmatory arms on N=20 paired seeds {0..19}
    h1_arms = [
        ("candA", n1["cand_a_label"], cand_a),
        ("candB", n1["cand_b_label"], cand_b),
        ("fastest_base", n1["fastest_baseline_label"], fast_base),
        ("adamw_ref", n1["adamw_ref_label"], adamw_ref),
    ]
    if n1.get("fastest_baseline_slug") != "muon":
        h1_arms.append(("muon_ref", n1["muon_ref_label"], muon_ref))

    for seed in range(20):
        for slug, label, opt in h1_arms:
            cfgs.append(
                _nanda_cfg(
                    f"V2-S6-01-H1_{slug}_s{seed}",
                    "v2_s6_01_nanda", "1A", label, opt,
                    seed=seed, search_budget=sb, stability_horizon=hm,
                    mech_eval_every=500 if seed < 5 else 2_500,
                    save_checkpoint=(seed < 5),
                    save_milestone_checkpoints=(seed < 5 and slug in ("candA", "candB", "fastest_base")),
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )

    # 2. H2 2x2 collapse factorial ({stock_ce, log1p_ce} x {no_clip, RowClip}) on Muon & Go-MUON across {0..19}
    h2_specs = [
        ("muon_stock_noclip", "H2: Muon + stock_ce (no-clip)", LossConfig(name="stock_ce"),
         OptimizerConfig(**{**muon_ref.__dict__, "row_clip_max_norm": None})),
        ("muon_stock_clip4", "H2: Muon + stock_ce + RowClip(4.0)", LossConfig(name="stock_ce"),
         OptimizerConfig(**{**muon_ref.__dict__, "row_clip_max_norm": 4.0})),
        ("muon_log1p_clip4", "H2: Muon + log1p_ce + RowClip(4.0)", LossConfig(name="log1p_ce"),
         OptimizerConfig(**{**muon_ref.__dict__, "row_clip_max_norm": 4.0})),
        ("gomuon_stock_noclip", "H2: Go-MUON + stock_ce (no-clip)", LossConfig(name="stock_ce"),
         OptimizerConfig(**{**cand_a.__dict__, "row_clip_max_norm": None})),
        ("gomuon_stock_clip4", "H2: Go-MUON + stock_ce + RowClip(4.0)", LossConfig(name="stock_ce"),
         OptimizerConfig(**{**cand_a.__dict__, "row_clip_max_norm": 4.0})),
        ("gomuon_log1p_noclip", "H2: Go-MUON + log1p_ce (no-clip)", LossConfig(name="log1p_ce"),
         OptimizerConfig(**{**cand_a.__dict__, "row_clip_max_norm": None})),
    ]
    for seed in range(20):
        for slug, label, loss_c, opt in h2_specs:
            cfgs.append(
                _nanda_cfg(
                    f"V2-S6-01-H2_{slug}_s{seed}",
                    "v2_s6_01_nanda", "control", label, opt,
                    seed=seed, search_budget=sb, stability_horizon=hm,
                    loss=loss_c, mech_eval_every=2_500,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )

    # 3. H2 50,000-step long-horizon stress test on seeds {0..4}
    for seed in range(5):
        for slug, label, opt in (
            ("candA_stress50k", f"H2 Stress 50k: {n1['cand_a_label']}", cand_a),
            ("candB_stress50k", f"H2 Stress 50k: {n1['cand_b_label']}", cand_b),
            ("muon_log1p_stress50k", "H2 Stress 50k: Muon + log1p_ce", muon_ref),
        ):
            cfgs.append(
                _nanda_cfg(
                    f"V2-S6-01-STRESS_{slug}_s{seed}",
                    "v2_s6_01_nanda", "control", label, opt,
                    seed=seed, search_budget=15_000, stability_horizon=35_000,
                    mech_eval_every=5_000,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )

    # 4. H4 memorizer negative control (random labels) on seeds {0..2}
    for seed in range(3):
        cfgs.append(
            _nanda_cfg(
                f"V2-S6-01-H4_random_label_candB_s{seed}",
                "v2_s6_01_nanda", "control", "H4 Memorizer Control: Random-Label (CandB)", cand_b,
                seed=seed, search_budget=2_000, stability_horizon=500,
                task_name="random_label_nanda", mech_eval_every=500, save_checkpoint=True,
                dashboard_url=dashboard_url, v2_root=v2_root,
            )
        )

    # 5. Unordered-pair commutativity sensitivity block on seeds {0..9}
    for seed in range(10):
        for slug, label, opt in (
            ("candA", n1["cand_a_label"], cand_a),
            ("candB", n1["cand_b_label"], cand_b),
            ("fastest_base", n1["fastest_baseline_label"], fast_base),
            ("adamw_ref", n1["adamw_ref_label"], adamw_ref),
        ):
            cfgs.append(
                _nanda_cfg(
                    f"V2-S6-01-UNORD_{slug}_s{seed}",
                    "v2_s6_01_nanda", "control", f"Unordered Split: {label}", opt,
                    seed=seed, search_budget=sb, stability_horizon=hm,
                    split_mode="unordered", mech_eval_every=2_500,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    return cfgs


def build_v2_s6_02_power_h5(
    dashboard_url: str | None = None,
    v2_root: Path = DEFAULT_V2_ROOT,
    manifest_path: Path = LOCK_MANIFEST_PATH,
) -> list[ExperimentConfig]:
    """Build Stage 6-02 (Power 2L 50% & 30% N=20 + 50% FB + arch bridges + H5 S5/ModDiv + sensitivity)."""
    m = _load_lock_manifest(manifest_path)
    p50 = m["power_2l_50"]
    p30 = m["power_2l_30"]
    h5 = m["h5_noncomm"]
    arch = m.get("primary_power_architecture", "grokfast")

    cfgs: list[ExperimentConfig] = []
    # 1. Power 2L 50% BS=512 (N=20, seeds 0..19)
    for seed in range(20):
        for slug, opt_key, lbl_key in (
            ("candA", "cand_a", "cand_a_label"),
            ("candB", "cand_b", "cand_b_label"),
            ("fastest_base", "fastest_baseline", "fastest_baseline_label"),
            ("adamw_ref", "adamw_ref", "adamw_ref_label"),
        ):
            cfgs.append(
                _power_cfg(
                    f"V2-S6-02-P50_{slug}_s{seed}",
                    "v2_s6_02_power_h5", "1A", p50[lbl_key], _opt_from_manifest(p50[opt_key]),
                    seed=seed, train_fraction=0.50, batch_size=512, power_architecture=arch,
                    search_budget=int(p50.get("search_budget", 8_000)),
                    stability_horizon=int(p50.get("stability_horizon", 10_000)),
                    save_checkpoint=(seed < 3 and slug in ("candA", "candB", "fastest_base")),
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    # 2. Power 2L 30% BS=512 (N=20, seeds 0..19)
    for seed in range(20):
        for slug, opt_key, lbl_key in (
            ("candA", "cand_a", "cand_a_label"),
            ("candB", "cand_b", "cand_b_label"),
            ("fastest_base", "fastest_baseline", "fastest_baseline_label"),
            ("adamw_ref", "adamw_ref", "adamw_ref_label"),
        ):
            cfgs.append(
                _power_cfg(
                    f"V2-S6-02-P30_{slug}_s{seed}",
                    "v2_s6_02_power_h5", "1A", p30[lbl_key], _opt_from_manifest(p30[opt_key]),
                    seed=seed, train_fraction=0.30, batch_size=512, power_architecture=arch,
                    search_budget=int(p30.get("search_budget", 15_000)),
                    stability_horizon=int(p30.get("stability_horizon", 10_000)),
                    save_checkpoint=(seed < 3 and slug in ("candA", "candB", "fastest_base")),
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    # 3. Power 2L 50% Full-Batch (N=10, seeds 0..9) + Cross-architecture bridges (`local_preln`, `openai_postln`, N=5 seeds 0..4)
    for seed in range(10):
        for slug, opt_key, lbl_key in (("candA", "cand_a", "cand_a_label"), ("candB", "cand_b", "cand_b_label"), ("fastest_base", "fastest_baseline", "fastest_baseline_label")):
            cfgs.append(
                _power_cfg(
                    f"V2-S6-02-P50FB_{slug}_s{seed}",
                    "v2_s6_02_power_h5", "1A", f"Power2L 50% FB: {p50[lbl_key]}", _opt_from_manifest(p50[opt_key]),
                    seed=seed, train_fraction=0.50, batch_size=None, power_architecture=arch,
                    search_budget=8_000, stability_horizon=10_000,
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    for bridge_arch in ("local_preln", "openai_postln"):
        for seed in range(5):
            for slug, opt_key, lbl_key in (("candA", "cand_a", "cand_a_label"), ("candB", "cand_b", "cand_b_label"), ("fastest_base", "fastest_baseline", "fastest_baseline_label")):
                cfgs.append(
                    _power_cfg(
                        f"V2-S6-02-BRIDGE_{bridge_arch}_{slug}_s{seed}",
                        "v2_s6_02_power_h5", "control", f"Bridge({bridge_arch}): {p50[lbl_key]}",
                        _opt_from_manifest(p50[opt_key]),
                        seed=seed, train_fraction=0.50, batch_size=512, power_architecture=bridge_arch,
                        search_budget=8_000, stability_horizon=10_000,
                        dashboard_url=dashboard_url, v2_root=v2_root,
                    )
                )
    # 4. H5 Non-Abelian S5 (N=10, seeds 0..9) + Order-Sensitive Mod-Div (N=10, seeds 0..9)
    for seed in range(10):
        for slug, opt_key, lbl_key in (
            ("candA", "cand_a", "cand_a_label"),
            ("candB", "cand_b", "cand_b_label"),
            ("muon", "muon_ref", "muon_ref_label"),
            ("adamw_tuned", "s5_adamw_tuned", "s5_adamw_tuned_label"),
        ):
            cfgs.append(
                _power_cfg(
                    f"V2-S6-02-H5-S5_{slug}_s{seed}",
                    "v2_s6_02_power_h5", "1A", f"S5: {h5[lbl_key]}", _opt_from_manifest(h5[opt_key]),
                    seed=seed, task_name="s5_power", modulus=120, train_fraction=0.50, batch_size=960,
                    power_architecture=arch, search_budget=25_000, stability_horizon=10_000,
                    save_checkpoint=(seed == 0 and slug in ("candA", "candB")),
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
        # Track 2 rigid spherical control on S5 across all 10 seeds (honest failure/slowdown rate)
        cfgs.append(
            _power_cfg(
                f"V2-S6-02-H5-S5_ctrl_spherical_s{seed}",
                "v2_s6_02_power_h5", "2", "S5 Track 2 Control: Spherical Residual + AdamW",
                OptimizerConfig(name="adamw", lr=1e-3, weight_decay=0.0),
                seed=seed, task_name="s5_power", modulus=120, train_fraction=0.50, batch_size=960,
                power_architecture="local_preln", model_overrides={"spherical_residuals": True, "normalized_readout": True},
                search_budget=25_000, stability_horizon=10_000,
                dashboard_url=dashboard_url, v2_root=v2_root,
            )
        )
        for slug, opt_key, lbl_key in (
            ("candA", "cand_a", "cand_a_label"),
            ("candB", "cand_b", "cand_b_label"),
            ("muon", "muon_ref", "muon_ref_label"),
            ("adamw_tuned", "moddiv_adamw_tuned", "moddiv_adamw_tuned_label"),
        ):
            cfgs.append(
                _power_cfg(
                    f"V2-S6-02-H5-MODDIV_{slug}_s{seed}",
                    "v2_s6_02_power_h5", "1A", f"ModDiv97: {h5[lbl_key]}", _opt_from_manifest(h5[opt_key]),
                    seed=seed, task_name="mod_div_power", modulus=97, train_fraction=0.50, batch_size=512,
                    power_architecture=arch, search_budget=10_000, stability_horizon=10_000,
                    save_checkpoint=(seed == 0 and slug in ("candA", "candB")),
                    dashboard_url=dashboard_url, v2_root=v2_root,
                )
            )
    # 5. Disjoint sensitivity sweeps on seeds {50..54} (training share f in {0.25, 0.40})
    for seed in range(50, 55):
        for frac, tag in ((0.25, "f25"), (0.40, "f40")):
            for slug, opt_key, lbl_key in (("candA", "cand_a", "cand_a_label"), ("candB", "cand_b", "cand_b_label"), ("fastest_base", "fastest_baseline", "fastest_baseline_label")):
                cfgs.append(
                    _power_cfg(
                        f"V2-S6-02-SENS_{tag}_{slug}_s{seed}",
                        "v2_s6_02_power_h5", "control", f"Sensitivity({tag}): {p50[lbl_key]}",
                        _opt_from_manifest(p50[opt_key]),
                        seed=seed, train_fraction=frac, batch_size=512, power_architecture=arch,
                        search_budget=15_000, stability_horizon=10_000,
                        dashboard_url=dashboard_url, v2_root=v2_root,
                    )
                )
    return cfgs


V2_STAGE_REGISTRY: dict[str, Callable[..., list[ExperimentConfig]]] = {
    "v2_s4r_diag": build_v2_s4r_diag,
    "v2_s4r_nanda": build_v2_s4r_nanda,
    "v2_s4r_power": build_v2_s4r_power,
    "v2_s4r_noncomm": build_v2_s4r_noncomm,
    "v2_s5_00_readout": build_v2_s5_00_readout,
    "v2_s5_01_ablations": build_v2_s5_01_ablations,
    "v2_s5_02_pe_sweep": build_v2_s5_02_pe_sweep,
    "v2_s6_01_nanda": build_v2_s6_01_nanda,
    "v2_s6_02_power_h5": build_v2_s6_02_power_h5,
}


def _check_clean_git(root: Path = PROJECT_ROOT) -> None:
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip()
    if status:
        raise RuntimeError(
            "Stage 6 confirmatory runs require a clean git working tree so git_commit uniquely "
            f"identifies the frozen code. Dirty paths:\n{status}"
        )


def run_v2_stage(
    stage_name: str,
    *,
    dashboard_url: str | None = None,
    only: str | None = None,
    auto_resume: bool = True,
    skip_existing: bool = True,
    require_clean_git: bool | None = None,
    v2_root: Path = DEFAULT_V2_ROOT,
    manifest_path: Path = LOCK_MANIFEST_PATH,
) -> list[dict[str, Any]]:
    """Execute a Campaign v2 stage with atomic crash recovery and live ETA reporting."""
    if stage_name not in V2_STAGE_REGISTRY:
        raise ValueError(f"Unknown v2 stage {stage_name!r}. Available: {sorted(V2_STAGE_REGISTRY)}")
    is_confirm = stage_name.startswith("v2_s6_")
    enforce_clean = is_confirm if require_clean_git is None else require_clean_git
    if enforce_clean:
        _check_clean_git()

    builder = V2_STAGE_REGISTRY[stage_name]
    if is_confirm:
        configs = builder(dashboard_url=dashboard_url, v2_root=v2_root, manifest_path=manifest_path)
    else:
        configs = builder(dashboard_url=dashboard_url, v2_root=v2_root)
    if only:
        configs = [c for c in configs if only in c.run_id]

    results: list[dict[str, Any]] = []
    stage_t0 = time.perf_counter()
    executed_times: list[float] = []

    for idx, cfg in enumerate(configs, 1):
        out_path = Path(cfg.train.results_dir) / cfg.stage / f"{cfg.run_id}.json"
        if skip_existing and out_path.exists():
            summary = json.loads(out_path.read_text(encoding="utf-8"))
            stab = summary.get("stability", {})
            print(
                f"[{idx}/{len(configs)}] SKIP {cfg.run_id} | "
                f"T_s99={stab.get('t_sustained_99')} T_ver99={stab.get('t_verified_99')} "
                f"W_s99={stab.get('w_sustained_99')} collapses={stab.get('collapse_count_after_99')}",
                flush=True,
            )
            results.append(summary)
            continue

        # Seamless crash recovery from periodic atomic .resume.pt bundle.
        resume_pt = Path(cfg.train.checkpoint_dir) / cfg.stage / f"{cfg.run_id}.resume.pt"
        if auto_resume and resume_pt.exists() and resume_pt.with_suffix(".meta.json").exists():
            cfg.train.resume_from = str(resume_pt)
            print(f"[{idx}/{len(configs)}] AUTO-RESUMING {cfg.run_id} from {resume_pt}...", flush=True)
        else:
            print(f"[{idx}/{len(configs)}] RUNNING {cfg.run_id} ({cfg.method_label})...", flush=True)

        t0 = time.perf_counter()
        summary = run_experiment(cfg)
        dt = time.perf_counter() - t0
        executed_times.append(dt)
        remaining = len(configs) - idx
        avg_dt = sum(executed_times) / len(executed_times)
        eta_min = (remaining * avg_dt) / 60.0

        if summary.get("status") == "numerical_failure":
            print(
                f"[{idx}/{len(configs)}] FAIL {cfg.run_id} step={summary['failed_step']} "
                f"({summary['reason']}) | dt={dt:.1f}s | ETA={eta_min:.1f}m",
                flush=True,
            )
        else:
            stab = summary["stability"]
            hw = summary.get("hardware", {})
            w_s = f"{stab['w_sustained_99']:.2f}s" if stab["w_sustained_99"] is not None else "DNF"
            w_v = f"{stab['w_verified_99']:.2f}s" if stab["w_verified_99"] is not None else "DNF"
            print(
                f"[{idx}/{len(configs)}] DONE {cfg.run_id} | "
                f"T_tr99={stab['t_train_99']} T_s99={stab['t_sustained_99']} "
                f"W_s99={w_s} W_ver99={w_v} E2E={summary['total_end_to_end_wall_s']:.1f}s "
                f"col={stab['collapse_count_after_99']} VRAM={hw.get('gpu_vram_peak_mb', 0):.0f}MB "
                f"RAM={hw.get('proc_ram_gb', 0):.2f}GB | ETA={eta_min:.1f}m",
                flush=True,
            )
        results.append(summary)

    total_m = (time.perf_counter() - stage_t0) / 60.0
    print(f"=== Stage {stage_name} complete: {len(results)}/{len(configs)} records in {total_m:.1f}m ===", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Campaign v2 experimental stage.")
    parser.add_argument("--stage", required=True, choices=sorted(V2_STAGE_REGISTRY))
    parser.add_argument("--dashboard-url", type=str, default=None)
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--no-auto-resume", action="store_true")
    parser.add_argument("--no-skip", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true", help="Override clean-git guard (never use for official S6!).")
    args = parser.parse_args()

    results = run_v2_stage(
        args.stage,
        dashboard_url=args.dashboard_url,
        only=args.only,
        auto_resume=not args.no_auto_resume,
        skip_existing=not args.no_skip,
        require_clean_git=(False if args.allow_dirty else None),
    )
    if any(r.get("status") == "numerical_failure" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
