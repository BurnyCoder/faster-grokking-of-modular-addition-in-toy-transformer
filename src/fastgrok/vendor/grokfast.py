"""Grokfast slow-gradient low-pass filters (local implementation).

Global context:
    Source: Jaerin Lee, Bong Gyun Kang, Kihoon Kim, and Kyoung Mu Lee (2024),
    "Grokfast: Accelerated Grokking by Amplifying Slow Gradients", arXiv:2405.20233.
    Upstream code: https://github.com/ironjr/grokfast/blob/93b2248e351d4bb9e4dda8ac32a6999b8970404b/grokfast.py
    The filters use cloned state and in-place updates. The archived runs use EMA.
    The training task and transformer can differ from the reference experiments.
"""

from collections import deque
from typing import Dict, Literal, Optional

import torch
import torch.nn as nn


def gradfilter_ma(
    m: nn.Module,
    grads: Optional[Dict[str, deque]] = None,
    window_size: int = 100,
    lamb: float = 5.0,
    filter_type: Literal["mean", "sum"] = "mean",
    warmup: bool = True,
    trigger: bool = False,
) -> Dict[str, deque]:
    """Apply Grokfast windowed moving-average filter in-place to `param.grad`.

    Local explanation:
        Maintains a per-parameter FIFO queue of past gradients of length `window_size`
        and adds `lamb * mean(queue)` to the current gradient once warmed up.
    Global context:
        Adapts `ironjr/grokfast/grokfast.py::gradfilter_ma`. Here the trigger
        suppresses filtering even when warmup is disabled.
    """
    # Allocate per-parameter FIFO deques on the first training iteration.
    if grads is None:
        grads = {
            n: deque(maxlen=window_size)
            for n, p in m.named_parameters()
            if p.requires_grad and p.grad is not None
        }

    for n, p in m.named_parameters():
        if p.requires_grad and p.grad is not None:
            # Clone detached gradient snapshot so later in-place writes do not mutate history.
            grads[n].append(p.grad.detach().clone())

            # Amplify low-frequency moving average once queue warmup completes and trigger is off.
            if (not warmup or len(grads[n]) == window_size) and not trigger:
                if filter_type == "mean":
                    avg = sum(grads[n]) / len(grads[n])
                elif filter_type == "sum":
                    avg = sum(grads[n])
                else:
                    raise ValueError(f"Unrecognized filter_type: {filter_type}")
                p.grad.add_(avg, alpha=lamb)

    return grads


def gradfilter_ema(
    m: nn.Module,
    grads: Optional[Dict[str, torch.Tensor]] = None,
    alpha: float = 0.98,
    lamb: float = 2.0,
) -> Dict[str, torch.Tensor]:
    """Apply Grokfast exponential moving-average filter in-place to `param.grad`.

    Local explanation:
        Updates per-parameter EMA `mu_t = alpha * mu_{t-1} + (1 - alpha) * g_t`
        and replaces `g_t <- g_t + lamb * mu_t` before `optimizer.step()`.
    Global context:
        Initialize from the first observed gradient as in upstream gradfilter_ema.
        Using separate buffers avoids overwriting the filter when adding to p.grad.
    """
    # Initialize EMA state from first-step detached clones to match upstream Appendix C code.
    if grads is None:
        grads = {
            n: p.grad.detach().clone()
            for n, p in m.named_parameters()
            if p.requires_grad and p.grad is not None
        }

    for n, p in m.named_parameters():
        if p.requires_grad and p.grad is not None:
            # Update EMA buffer in-place: mu_t = alpha * mu_{t-1} + (1 - alpha) * g_t.
            grads[n].mul_(alpha).add_(p.grad.detach(), alpha=1.0 - alpha)
            # Amplify slow-varying gradient component in-place: g_hat = g_t + lamb * mu_t.
            p.grad.add_(grads[n], alpha=lamb)

    return grads
