"""Top-level abstracted experiment pipeline wrapper.

Global context:
    Serves as the single readable entry point orchestrating modular phases:
      1. `configure_determinism_and_precision` (seeds + TF32 disabled)
      2. `build_dataset` (ordered-pair split on the selected device)
      3. `build_model` (local one- or two-layer variants and optional Track 2 init)
      4. `build_optimizer` (upstream libraries + Go-MUON + composable controls)
      5. `run_training_loop` (timed updates, scheduled evaluation, diagnostics, export)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastgrok.config import ExperimentConfig, configure_determinism_and_precision, load_env_defaults
from fastgrok.data import build_dataset
from fastgrok.models import build_model
from fastgrok.optimizers import build_optimizer
from fastgrok.trainer import run_training_loop


def _protect_archive(cfg: ExperimentConfig) -> None:
    """Keep new runs out of the frozen results/stage* trees read by the publisher."""
    root = Path(__file__).resolve().parents[2]
    result = Path(cfg.train.results_dir) / cfg.stage / f"{cfg.run_id}.json"
    checkpoint = Path(cfg.train.checkpoint_dir) / cfg.stage / f"{cfg.run_id}.pt"
    if result.resolve().parent.parent == root / "results" and result.parent.name.startswith("stage"):
        raise ValueError("Frozen screening archive. Specify a separate train.results_dir for new runs.")
    if cfg.train.save_checkpoint and checkpoint.exists():
        raise FileExistsError(f"Existing checkpoint {checkpoint}. Specify a fresh run ID or directory.")


def run_experiment(cfg: ExperimentConfig) -> dict[str, Any]:
    """Return a run summary or a numerical_failure record without stability scores."""
    load_env_defaults()
    _protect_archive(cfg)
    device = configure_determinism_and_precision(cfg.train.seed, cfg.train.device)

    # Phase 1: Construct a split with disjoint ordered pairs.
    dataset = build_dataset(cfg.task, device=device)

    # Phase 2: Isolate initialization from the dataset RNG. Identical seeds do
    # not guarantee identical weights across platforms or model variants.
    configure_determinism_and_precision(cfg.train.seed, device.type)
    model = build_model(
        cfg=cfg.model,
        vocab_size=dataset.vocab_size,
        num_classes=dataset.num_classes,
        seq_len=dataset.seq_len,
        device=device,
    )

    # Phase 3: Build optimizer (set capturable=True automatically for CUDA CUDAGraph mode).
    cfg.optimizer.capturable = cfg.train.execution_mode == "cudagraph" and device.type == "cuda"
    comp_opt = build_optimizer(model, cfg.optimizer)

    # Phase 4: Execute training, stability-aware evaluation, mechanistic diagnostics & JSON export.
    return run_training_loop(cfg, model, dataset, comp_opt, device)
