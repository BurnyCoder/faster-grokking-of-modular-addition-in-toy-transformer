"""Fast Grokking package for modular-addition toy Transformer benchmarking.

Global context:
    Implements a unified, GPU-resident, leakage-free experimental harness to reproduce
    2022-2026 fast-grokking state of the art (AdamW, Grokfast, OrthoGrad/StableMax,
    Muon/Lean5, Polar Express, NorMuon, MuonHyperball, AngularMuown, SOAP, EGD-RSVD,
    Clip to Grok, Go-MUON) and evaluate combined curvature/spectral + norm-control +
    accurate-cross-entropy methods on canonical Nanda 1L (p=113) and Power 2L (p=97)
    toy Transformers plus non-commutative S5 and modular-division negative controls.
"""

from fastgrok.config import (
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimizerConfig,
    TaskConfig,
    TrainConfig,
)

__all__ = [
    "ExperimentConfig",
    "LossConfig",
    "ModelConfig",
    "OptimizerConfig",
    "TaskConfig",
    "TrainConfig",
]
