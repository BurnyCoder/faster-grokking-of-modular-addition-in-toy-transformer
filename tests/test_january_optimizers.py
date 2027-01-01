"""Catch mislabeled optimizer comparisons before the first update."""

import pytest
import torch

from fastgrok.config import OptimizerConfig
from fastgrok.optimizers import build_optimizer, polar_factor


@pytest.mark.parametrize(
    ("name", "option", "value"),
    [
        ("muon", "polar_method", "exact_svd"),
        ("go_muon", "polar_dtype", "float64"),
        ("angular_muown", "polar_steps", 0),
        ("go_muon", "nesterov", False),
        ("angular_muown", "nesterov", False),
        ("c_muon", "cautious_scale_wd", True),
    ],
)
def test_invalid_ablation_fails_before_parameter_access(name, option, value):
    """A malformed JSON setting must fail before hooks or parameter groups exist."""
    config = OptimizerConfig(**{"name": name, option: value})
    with pytest.raises(ValueError, match=option):
        build_optimizer(torch.nn.Module(), config)


def test_direct_polar_call_rejects_unknown_algorithm():
    """An unrecognized method must never silently select the simple polynomial."""
    with pytest.raises(ValueError, match="polar_method"):
        polar_factor(torch.eye(2), method="exact_svd")


def test_svd_rejects_unimplemented_low_precision():
    """The compact SVD uses float32 even after its float64 normalization."""
    with pytest.raises(ValueError, match="polar_dtype"):
        polar_factor(torch.eye(2), method="svd", polar_dtype="bfloat16")
