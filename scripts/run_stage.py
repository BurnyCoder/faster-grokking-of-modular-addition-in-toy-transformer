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


STAGE_REGISTRY: dict[str, Callable[[str | None], list[ExperimentConfig]]] = {
    "stage1": build_stage1_configs,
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
