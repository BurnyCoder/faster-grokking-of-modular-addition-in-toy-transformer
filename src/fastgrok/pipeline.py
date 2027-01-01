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

import os
import platform
import subprocess
from pathlib import Path
from typing import Any

import torch

from fastgrok.config import ExperimentConfig, configure_determinism_and_precision, load_env_defaults
from fastgrok.data import build_dataset
from fastgrok.models import build_model, state_dict_sha256
from fastgrok.optimizers import build_optimizer
from fastgrok.trainer import run_training_loop


def _git_provenance(root: Path) -> dict[str, Any]:
    """Record exact git commit SHA and working-tree cleanliness for audit provenance."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return {"git_commit": sha, "git_dirty": bool(status)}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": None}


def _software_env(device: torch.device) -> dict[str, Any]:
    """Capture runtime software, device, and precision flags."""
    env: dict[str, Any] = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_type": device.type,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32) if device.type == "cuda" else False,
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32) if device.type == "cuda" else False,
    }
    return env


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
    root = Path(__file__).resolve().parents[2]
    prev_det = torch.are_deterministic_algorithms_enabled()
    if cfg.train.deterministic_algorithms:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        device = configure_determinism_and_precision(cfg.train.seed, cfg.train.device)

        # Phase 1: Construct a split with disjoint pairs and SHA-256 index digest.
        dataset = build_dataset(cfg.task, device=device)

        # Phase 2: Isolate initialization from the dataset RNG and certify initial weights.
        configure_determinism_and_precision(cfg.train.seed, device.type)
        model = build_model(
            cfg=cfg.model,
            vocab_size=dataset.vocab_size,
            num_classes=dataset.num_classes,
            seq_len=dataset.seq_len,
            device=device,
        )
        init_weight_sha = state_dict_sha256(model)

        # Phase 3: Build optimizer (set capturable=True automatically for CUDA CUDAGraph mode).
        cfg.optimizer.capturable = cfg.train.execution_mode == "cudagraph" and device.type == "cuda"
        comp_opt = build_optimizer(model, cfg.optimizer)

        provenance = {
            **_git_provenance(root),
            "software_env": _software_env(device),
            "init_weight_sha256": init_weight_sha,
            "split_indices_sha256": dataset.split_indices_sha256,
            "split_mode": dataset.split_mode,
            "deterministic_algorithms": bool(cfg.train.deterministic_algorithms),
        }

        # Phase 4: Execute training, stability-aware evaluation, mechanistic diagnostics & JSON export.
        return run_training_loop(cfg, model, dataset, comp_opt, device, provenance=provenance)
    finally:
        if cfg.train.deterministic_algorithms:
            torch.use_deterministic_algorithms(prev_det)
