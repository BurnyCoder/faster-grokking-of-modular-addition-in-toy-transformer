"""OrthoGrad (PerpGrad) radial gradient projection (verbatim upstream algorithm).

Global context:
    Source: Lucas Prieto, Melih Barsbey, Pedro A. M. Mediano, and Tolga Birdal (2025),
    "Grokking at the Edge of Numerical Stability", ICLR 2025, arXiv:2501.04697.
    Upstream code: https://github.com/LucasPrietoAl/grokking-at-the-edge-of-numerical-stability/blob/main/orthograd.py
    Role in harness: Removes the radial Naive Loss Minimization (NLM) gradient component
    parallel to each parameter tensor before the optimizer update.
"""

from typing import Iterable

import torch


@torch.no_grad()
def orthogonalize_gradients_to_weights(
    params: Iterable[torch.nn.Parameter],
    rescale: bool = True,
    eps: float = 1e-30,
) -> None:
    """Project each parameter's gradient orthogonal to its current weight vector.

    Local explanation:
        Computes `g_orth = g - ((w . g) / (w . w + eps)) * w` per flattened parameter
        tensor and optionally rescales `g_orth` to preserve `||g||_2`.
    Global context:
        Implements Eq. (11)-(12) of Prieto et al. (2025, arXiv:2501.04697) and exact
        upstream `_orthogonalize_gradients` from `LucasPrietoAl/orthograd.py`, usable
        either standalone or inside any hybrid optimizer group (e.g., interface readout).
    """
    for p in params:
        if p.grad is None:
            continue
        # Flatten weight and gradient into 1D views matching upstream per-tensor projection.
        w = p.reshape(-1)
        g = p.grad.reshape(-1)
        # Compute radial projection coefficient (w . g) / (||w||_2^2 + eps).
        w_norm_sq = torch.dot(w, w) + eps
        proj = torch.dot(w, g) / w_norm_sq
        # Subtract radial NLM component parallel to current weights.
        g_orth = g - proj * w
        if rescale:
            # Preserve original L2 gradient norm exactly as in upstream `orthograd.py`.
            g_norm = g.norm(2)
            g_orth_norm = g_orth.norm(2) + eps
            g_orth = g_orth * (g_norm / g_orth_norm)
        p.grad.copy_(g_orth.view_as(p.grad))


class OrthoGrad(torch.optim.Optimizer):
    """Wrapper optimizer applying per-tensor OrthoGrad before a base optimizer step.

    Local explanation:
        Delegates parameter groups to `base_optimizer_cls` after removing radial NLM
        gradient components via `orthogonalize_gradients_to_weights`.
    Global context:
        Directly matches `LucasPrietoAl/orthograd.py::OrthoGrad` while forwarding
        extra kwargs (`lr`, `weight_decay`, `betas`, `momentum`, etc.) cleanly.
    """

    def __init__(
        self,
        params,
        base_optimizer_cls=torch.optim.SGD,
        rescale: bool = True,
        **base_kwargs,
    ) -> None:
        # Store rescale flag in defaults and initialize base optimizer sharing param_groups.
        defaults = dict(rescale=rescale)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer_cls(self.param_groups, **base_kwargs)
        # Keep wrapper param_groups synchronized with base_optimizer param_groups.
        self.param_groups = self.base_optimizer.param_groups

    def step(self, closure=None):
        """Orthogonalize gradients to weights in-place, then run wrapped optimizer step."""
        for group in self.param_groups:
            orthogonalize_gradients_to_weights(
                group["params"],
                rescale=group.get("rescale", True),
            )
        return self.base_optimizer.step(closure)
