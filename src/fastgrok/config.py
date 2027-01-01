"""Typed experiment configuration, .env loading, and deterministic precision setup.

Global context:
    Centralizes all hyperparameters for tasks, architectures, losses, optimizers,
    and stability-aware evaluation protocols specified in `reports/preregistration.md`.
    For CUDA, requests highest float32 matmul precision and disables cuDNN TF32.
    These settings alone do not ensure reproducible reductions or gradients.
    https://docs.pytorch.org/docs/2.11/notes/numerical_accuracy.html
"""

from __future__ import annotations

import dataclasses
import json
import os
import random
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import torch
from dotenv import load_dotenv

# On Windows without MSVC, disable Dynamo for this process, including EO SOAP.
HAS_WINDOWS_CL = (os.name != "nt") or (shutil.which("cl") is not None)
if not HAS_WINDOWS_CL:
    torch._dynamo.config.disable = True

TaskName = Literal[
    "mod_add_nanda",
    "mod_sub_nanda",
    "mod_add_power",
    "mod_div_power",
    "s5_power",
    "s5_nanda",
    "random_label_nanda",
]
ModelName = Literal["nanda_1l", "power_2l"]
LossName = Literal["log1p_ce", "stock_ce", "fp64_ce", "stablemax", "harmonic", "r2g"]
OptimizerName = Literal[
    "adamw",
    "lion",
    "muon",
    "lean5",
    "normuon",
    "muon_hyperball",
    "angular_muown",
    "go_muon",
    "soap",
    "scion",
    "orthograd_adamw",
    "orthograd_sgd",
    "grokfast_ema",
    "egd_rsvd",
    "egd_svd",
    "gradnorm_adamw",
    "c_adamw",
    "c_muon",
    "random_ortho",
]
ExecutionMode = Literal["gpu_resident", "eager_reference", "compile", "cudagraph"]


@dataclass
class TaskConfig:
    """Dataset and train/test split configuration."""

    name: TaskName = "mod_add_nanda"
    modulus: int = 113
    train_fraction: float = 0.30
    split_seed: int = 101
    batch_size: Optional[int] = None  # None = full-batch (Nanda 1L default)
    drop_last: bool = False
    power_exact_vocab_logits: bool = True  # Matches cliptogrok/grokfast (p+2 logits)
    # "ordered" matches Power/Nanda; "unordered" groups {(a,b),(b,a)} wholly in one split.
    split_mode: Literal["ordered", "unordered"] = "ordered"


@dataclass
class ModelConfig:
    """Toy Transformer architecture and Track 2 geometric-intervention flags."""

    name: ModelName = "nanda_1l"
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 1
    d_mlp: int = 512
    mlp_bias: bool = False  # In the one-layer model only. See https://arxiv.org/pdf/2608.07436 Appendix A.
    # Track 2 controlled initialization & geometry flags (all disabled in Track 1A)
    init_embed_scale: float = 1.0  # 1/16 = 0.0625 for Hampton et al. 2611.03156 Track 2
    init_sphere_norm: Optional[float] = None  # cliptogrok project_to_sphere (Track 2 ONLY)
    init_sphere_pattern: Literal["all", "edge", "edge_ln"] = "all"
    normalized_readout: bool = False  # Track 2 unit-norm readout with scale tau
    readout_tau: float = 10.0
    spherical_residuals: bool = False  # Track 2 Yildirim 2603.05228 negative control
    # Old JSON has no selector. Preserve its unnormalized attention skip ("local_preln").
    # "grokfast" matches ironjr/grokfast & cliptogrok; "openai_postln" matches openai/grok.
    power_architecture: Literal["local_preln", "grokfast", "openai_postln"] = "local_preln"
    scale_readout_with_embeddings: bool = False  # True only for the historical Nanda intervention


@dataclass
class LossConfig:
    """Loss function and auxiliary representation regularizer settings."""

    name: LossName = "log1p_ce"
    harmonic_exponent: float = 1.0  # Baek et al. 2502.01628 HarMax exponent n
    r2g_alpha: float = 0.08  # Tao et al. 2612.26251 repulsion coefficient
    r2g_eps: float = 1e-6


@dataclass
class OptimizerConfig:
    """Optimizer, spectral/curvature settings, and composable interface controls."""

    name: OptimizerName = "go_muon"
    lr: float = 0.05  # Primary (2D matrix or global) learning rate
    aux_lr: float = 1e-3  # Auxiliary AdamW lr for embeddings/readout/1D params
    weight_decay: float = 0.0  # Interpretation depends on optimizer, e.g. SGD uses an L2 penalty.
    aux_weight_decay: float = 1.0  # Auxiliary AdamW decoupled weight decay
    beta1: float = 0.9
    beta2: float = 0.98  # Configurable second coefficient, including for auxiliary AdamW.
    momentum: float = 0.95  # Muon/Go-MUON momentum (Go-MUON default 0.8 via preset)
    nesterov: bool = True
    warmup_steps: int = 10
    # Spectral / Polar orthogonalization parameters
    polar_method: Literal["polar_express", "ns5", "svd"] = "polar_express"
    polar_steps: int = 5
    polar_dtype: Literal["float32", "bfloat16"] = "float32"
    spectral_scale: bool = True  # Optional aspect factor in Muon, NorMuon, C-Muon and GO-MUON.
    apply_spectral_to_embed_head: bool = False
    # Go-MUON Kronecker curvature parameters (Che 2026 arXiv:2608.09763)
    kfac_refresh_k: int = 4
    kfac_beta_b: float = 0.97
    kfac_eig_floor: float = 1e-6
    # True = v1 local trace-norm before EMA; False = trace-preserving Che Eqs. 17-22 EMA.
    kfac_pre_normalize_b: bool = True
    # AngularMuown / NorMuon / MuonHyperball parameters
    angular_c: float = 0.001
    angular_p: float = 1.0
    angular_warmup: int = 100
    angular_warmup_radial: bool = False  # Warm up radial Adam LR alongside angular LR when True.
    angular_radial_wd: Optional[float] = None  # Optional override for shrinkage-matched ablations.
    hyperball_radius: Optional[float] = None
    # Composable interventions (strictly toggled for clean causal ablations)
    row_clip_max_norm: Optional[float] = None  # Post-step per-row L2 clip (init_norm=None in Track 1A)
    row_clip_1d: bool = False  # Include 1D gains and biases when enabled.
    row_clip_skip_pos: bool = True  # True = Track 1A default; False = upstream cliptogrok mask.
    use_orthograd_interface: bool = False  # OrthoGrad on embeddings & readout only
    use_grokfast_ema: bool = False
    grokfast_alpha: float = 0.98
    grokfast_lamb: float = 2.0
    cautious_scale_wd: bool = False  # Strictly False by default (avoids 2411.16085 Alg. 2 confound)
    # Isolates C-Muon mask vs norm boost: "active_frac" (v1), "frobenius_match", or "none".
    cautious_rescale: Literal["active_frac", "frobenius_match", "none"] = "active_frac"
    haar_correct: bool = False  # True applies Mezzadri (2007) QR sign correction in random_ortho.
    egd_rank: Optional[int] = 36
    gradnorm_c: float = 1.0
    capturable: bool = False  # Set True automatically when execution_mode == "cudagraph"


@dataclass
class TrainConfig:
    """Training horizon, evaluation cadence, systems mode, and logging paths."""

    seed: int = 101  # Default screening seed (never 0..19 confirmation seeds!)
    search_budget: int = 10_000
    stability_horizon: int = 10_000  # Mandatory post-crossing verification H_min (no truncation!)
    eval_every_early: int = 10  # Every 10 steps for t <= eval_early_until
    eval_early_until: int = 2_000
    eval_every_late: int = 50  # Every 50 steps for t > eval_early_until
    train_drop_trigger_acc: float = 0.99  # Every-step trigger post-memorization (Janati 2608.07436)
    mech_eval_every: int = 500  # Cadence for DFT / norm / NLM diagnostics
    execution_mode: ExecutionMode = "gpu_resident"
    device: str = "cuda"
    save_checkpoint: bool = False
    resume_from: Optional[str] = None
    checkpoint_every_steps: int = 0  # Periodic atomic .resume.* crash-recovery snapshot cadence
    checkpoint_every_minutes: float = 0.0  # Wall-clock fallback snapshot cadence in minutes
    save_milestone_checkpoints: bool = False  # Save H4 milestone snapshots at T_tr99/T_f99/T_s99
    deterministic_algorithms: bool = False  # Opt-in torch.use_deterministic_algorithms(True)
    live_dashboard_url: Optional[str] = None
    log_dir: str = "logs"
    results_dir: str = "results"
    checkpoint_dir: str = "checkpoints"

    @property
    def total_budget(self) -> int:
        """Scheduled updates, including follow-up. Numerical failures stop a run early."""
        return self.search_budget + self.stability_horizon


@dataclass
class ExperimentConfig:
    """Top-level manifest for one complete reproducible training + evaluation run."""

    run_id: str = "S1-01"
    stage: str = "stage1"
    track: Literal["1A", "1B", "2", "control", "ablation"] = "1A"
    method_label: str = ""  # Optional display name. The optimizer configuration defines the method.
    notes: str = ""
    task: TaskConfig = field(default_factory=TaskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize full configuration hierarchy to a plain JSON-compatible dict."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialize configuration to formatted JSON string."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        """Reconstruct a typed ExperimentConfig from a serialized dictionary."""
        model = dict(data["model"])
        # Older code matched "embed" anywhere, including "unembed.weight".
        # Preserve its initialization when opening archived configurations.
        if model.get("name", "nanda_1l") == "nanda_1l" and model.get("init_embed_scale", 1.0) != 1.0:
            model.setdefault("scale_readout_with_embeddings", True)
        return cls(
            run_id=data["run_id"],
            stage=data.get("stage", "stage1"),
            track=data.get("track", "1A"),
            method_label=data.get("method_label", ""),
            notes=data.get("notes", ""),
            task=TaskConfig(**data["task"]),
            model=ModelConfig(**model),
            loss=LossConfig(**data["loss"]),
            optimizer=OptimizerConfig(**data["optimizer"]),
            train=TrainConfig(**data["train"]),
        )


def load_env_defaults() -> dict[str, str]:
    """Load local `.env` overrides if present without requiring secrets."""
    load_dotenv(override=False)
    return {
        "device": os.getenv("FASTGROK_DEVICE", "cuda"),
        "log_dir": os.getenv("FASTGROK_LOG_DIR", "logs"),
        "results_dir": os.getenv("FASTGROK_RESULTS_DIR", "results"),
        "checkpoint_dir": os.getenv("FASTGROK_CHECKPOINT_DIR", "checkpoints"),
        "hf_namespace": os.getenv("FASTGROK_HF_NAMESPACE", "BurnyCoder"),
    }


def configure_determinism_and_precision(seed: int, device: str | None = None) -> torch.device:
    """Seed CPU RNGs and avoid CUDA discovery when CPU is explicitly requested.

    An archived configuration may request CUDA. FASTGROK_DEVICE=cpu takes
    precedence. Seeding does not guarantee bitwise cross-platform agreement.
    https://docs.pytorch.org/docs/stable/notes/randomness.html
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device == "cpu" or os.getenv("FASTGROK_DEVICE", "").lower() == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Disable TF32 so matmuls use true 23-bit IEEE-754 float32 mantissa.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        return torch.device("cuda")
    return torch.device("cpu")
