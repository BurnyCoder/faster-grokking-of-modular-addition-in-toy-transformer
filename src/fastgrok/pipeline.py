"""Top-level abstracted experiment pipeline wrapper.

Global context:
    Serves as the single readable entry point orchestrating modular phases:
      1. `configure_determinism_and_precision` (seeds + TF32 disabled)
      2. `build_dataset` (GPU-resident disjoint train/test algebraic dataset)
      3. `build_model` (canonical Nanda 1L / Power 2L + optional Track 2 init)
      4. `build_optimizer` (upstream libraries + Go-MUON + composable controls)
      5. `run_training_loop` (CUDA-timed training, stability eval, mechanistic probes, export)
"""

from __future__ import annotations

from typing import Any

from fastgrok.config import ExperimentConfig, configure_determinism_and_precision, load_env_defaults
from fastgrok.data import build_dataset
from fastgrok.models import build_model
from fastgrok.optimizers import build_optimizer
from fastgrok.trainer import run_training_loop


def run_experiment(cfg: ExperimentConfig) -> dict[str, Any]:
    """Execute one complete reproducible experiment end-to-end and return summary dict."""
    load_env_defaults()
    device = configure_determinism_and_precision(cfg.train.seed)
    if cfg.train.device == "cpu":
        import torch

        device = torch.device("cpu")

    # Phase 1: Construct strictly disjoint GPU-resident train/test dataset.
    dataset = build_dataset(cfg.task, device=device)

    # Phase 2: Re-seed model initialization from `cfg.train.seed` so every Track 1A
    # optimizer receives bit-for-bit identical initial weights W_0 regardless of dataset RNG.
    configure_determinism_and_precision(cfg.train.seed)
    model = build_model(
        cfg=cfg.model,
        vocab_size=dataset.vocab_size,
        num_classes=dataset.num_classes,
        seq_len=dataset.seq_len,
        device=device,
    )

    # Phase 3: Build optimizer (set capturable=True automatically for CUDA CUDAGraph mode).
    if cfg.train.execution_mode == "cudagraph" and device.type == "cuda":
        cfg.optimizer.capturable = True
    comp_opt = build_optimizer(model, cfg.optimizer)

    # Phase 4: Execute training, stability-aware evaluation, mechanistic diagnostics & JSON export.
    return run_training_loop(cfg, model, dataset, comp_opt, device)
