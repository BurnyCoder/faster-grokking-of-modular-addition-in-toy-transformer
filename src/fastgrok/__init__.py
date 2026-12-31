"""Screening harness for training small transformers on finite algebraic tasks.

See reports/reviews/technical-audit.md for differences from reference
architectures, the ordered-pair split, optimizer variants and monitoring limits.
The implementation supports CPU checks and separate GPU training.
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
