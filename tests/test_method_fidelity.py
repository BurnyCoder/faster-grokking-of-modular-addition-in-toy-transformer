"""Numerical edge cases and optimizer state checks using CPU tensors."""

import pytest
import torch

from fastgrok.config import OptimizerConfig
from fastgrok.losses import harmonic_logits, stablemax_cross_entropy
from fastgrok.optimizers import CompositeOptimizer


def test_harmonic_preserves_nearby_class_order_and_gradient():
    """Direct distances distinguish classes that the norm expansion can tie."""
    h = torch.ones(1, 128, requires_grad=True)
    weights = torch.zeros(113, 128)
    weights[:2] = 1
    weights[0, 0] += 1e-4
    weights[1, 0] += 2e-5
    scores = harmonic_logits(h, weights)
    ref = -(h.double() - weights.double()).norm(dim=-1).log()
    torch.testing.assert_close(scores[0].double(), ref, atol=1e-6, rtol=1e-6)
    assert scores.argmax().item() == 1
    assert torch.autograd.grad(scores[0, 1], h)[0].norm() > 0


def test_stablemax_avoids_overflow_in_sum_of_finite_scores():
    """Compare with the piecewise probability definition in Prieto et al., Eqs. 5–6."""
    z = torch.tensor([[3e38, -3e38, 2e38], [0.0, -0.5, 1.0]], requires_grad=True)
    target = torch.tensor([1, 0])
    loss = stablemax_cross_entropy(z, target)
    x = z.double()
    s = torch.where(x >= 0, x + 1, (1 - x.clamp_max(0)).reciprocal())
    ref = -(s / s.sum(-1, keepdim=True))[torch.arange(len(target)), target].log().mean()
    torch.testing.assert_close(loss.double(), ref, atol=1e-5, rtol=1e-6)
    torch.testing.assert_close(torch.autograd.grad(loss, z)[0], torch.autograd.grad(ref, z)[0])


def test_grokfast_restores_ema_to_parameter_dtype_and_checks_optimizer_count():
    """Replay the trainer's CPU deserialization without requiring any accelerator."""
    model = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
    base = torch.optim.AdamW(model.parameters())
    opt = CompositeOptimizer(model, [base], OptimizerConfig(name="grokfast_ema"), [], [])
    state = opt.state_dict()
    state["grokfast_state"] = {"weight": torch.ones(1, 2, dtype=torch.float32)}
    opt.load_state_dict(state)
    restored = opt.state_dict()["grokfast_state"]["weight"]
    torch.testing.assert_close(restored, torch.ones_like(model.weight))
    with pytest.raises(ValueError, match="optimizer count"):
        opt.load_state_dict(dict(state, optimizers=[]))
