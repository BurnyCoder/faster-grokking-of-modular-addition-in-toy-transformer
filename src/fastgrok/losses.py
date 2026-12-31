"""Numerically verified loss functions and auxiliary geometric regularizers.

Global context:
    Implements:
      - `stock_cross_entropy`: standard PyTorch float32 F.cross_entropy (retained for H2
        reproduction of float32 Softmax Collapse & Muon post-grokking collapse).
      - `accurate_cross_entropy`: Barron et al. (2026, arXiv:2610.31642) & Hampton et al.
        (2026, arXiv:2611.03156 §S6.1) cancellation-resistant `softplus(logsumexp)` using
        exact non-target gather (zero `-inf` masking -> zero autograd NaNs; generalizes
        Janati et al., 2026, arXiv:2608.07436 App. J.1 `log1p` CE).
      - `float64_cross_entropy`: exact IEEE-754 float64 reference control.
      - `stablemax_cross_entropy`: Prieto et al. (2025, arXiv:2501.04697 Eqs. 5-6).
      - `harmonic_loss`: Baek et al. (2025, arXiv:2502.01628 Eq. 2).
      - `r2g_repulsion_loss`: Tao et al. (2026, arXiv:2612.26251 Eq. 3) adapted with exact
        derangements, batch-size normalization, and input-only token values (zero target leak).
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F

from fastgrok.config import LossConfig
from fastgrok.models import ForwardAux


def stock_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Standard PyTorch float32 cross-entropy (used for H2 collapse comparison)."""
    return F.cross_entropy(logits, targets)


def float64_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Higher-precision cancellation-resistant cross-entropy reference control."""
    return accurate_cross_entropy(logits.to(torch.float64), targets)


def accurate_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cancellation-resistant cross-entropy with zero-sum gradients in real arithmetic.

    Local explanation:
        For each sample i with true class y_i, gathers all C - 1 non-target logits
        `z_{j != y_i}` without `-inf` masking, computes `m_neg = logsumexp_{j != y_i}(z_j - z_{y_i})`,
        and evaluates `softplus(m_neg) = log1p(exp(m_neg))` using stable branch switching
        (`log1p(exp(x))` for x <= 0, `x + log1p(exp(-x))` for x > 0).
    Global context:
        Implements Barron et al. (2026, arXiv:2610.31642) / Hampton et al. (2026,
        arXiv:2611.03156 §S6.1) — curing the float32 margin-16 gradient cancellation that
        causes Muon post-grokking collapse (Janati et al., 2026, arXiv:2608.07436 §4.4).
    """
    B, C = logits.shape
    # Gather true-class logit z_y of shape (B, 1).
    t_col = targets.unsqueeze(-1)
    z_y = logits.gather(dim=-1, index=t_col)
    # Zero-sync, CUDAGraph-safe integer gather of all C - 1 non-target logits (Review #2 C4).
    # Avoids boolean masking (`aten::nonzero` host sync) and `-inf` masking (0*inf NaNs).
    idx = torch.arange(C - 1, device=logits.device, dtype=torch.long).unsqueeze(0)
    other_idx = idx + (idx >= t_col).to(torch.long)
    z_other = logits.gather(dim=-1, index=other_idx)
    # Margin difference delta_j = z_j - z_y; negative log-margin x = logsumexp(delta).
    x = torch.logsumexp(z_other - z_y, dim=-1)
    # Exact branch-free softplus using torch.log1p (accurate down to float32 underflow ~1e-38).
    loss_per_sample = torch.where(
        x > 0.0,
        x + torch.log1p(torch.exp(-x.clamp(min=0.0))),
        torch.log1p(torch.exp(x.clamp(max=0.0))),
    )
    return loss_per_sample.mean()


def _stablemax_scores(logits: torch.Tensor) -> torch.Tensor:
    """Positive scores from https://arxiv.org/pdf/2501.04697, Eqs. 5–6."""
    # Keep both branches finite even at x=1 where the unused denominator vanishes.
    return torch.where(logits >= 0.0, logits + 1.0, 1.0 / (1.0 - logits.clamp(max=0.0)))


def prediction_probabilities(logits: torch.Tensor, loss_cfg: Optional[LossConfig] = None) -> torch.Tensor:
    """Normalize predict_logits with the same probability link used for training."""
    scores = logits.to(torch.float64)
    if loss_cfg is not None and loss_cfg.name == "stablemax":
        scores = _stablemax_scores(scores)
        return scores / scores.sum(dim=-1, keepdim=True)
    return scores.softmax(dim=-1)


def stablemax_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """StableMax cross-entropy preventing exponential Softmax Collapse.

    Local explanation:
        Applies exact piecewise algebraic map `s(x) = x + 1` for `x >= 0` and
        `s(x) = 1 / (1 - x)` for `x < 0`, then computes `-log(s(z_y) / sum_j s(z_j))`.
    Global context:
        Matches Prieto et al. (2025, arXiv:2501.04697 Eqs. 5-6) exactly (without
        discontinuity-introducing eps in the denominator since 1 - x > 1 for x < 0).
    """
    s_x = _stablemax_scores(logits)
    log_probs = torch.log(s_x) - torch.log(s_x.sum(dim=-1, keepdim=True))
    return -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).mean()


def harmonic_logits(
    final_hidden: torch.Tensor,
    readout_weight: torch.Tensor,
    exponent: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute Harmonic Loss Euclidean-distance log-probabilities `-n * log(||w_c - x||_2)`.

    Local explanation:
        Matches Baek, Liu, Tyagi, & Tegmark (2025, arXiv:2502.01628 Eq. 2) so that
        `argmax_c harmonic_logits == argmin_c ||w_c - x||_2` even when unnormalized
        readout rows have unequal L2 norms (Adversarial Review #5 C3).
    """
    dists = torch.cdist(final_hidden, readout_weight, p=2.0).clamp(min=eps)
    return -exponent * torch.log(dists)


def get_readout_weight(model: Any) -> torch.Tensor:
    """Extract output readout matrix `(C, D)` from Nanda (`unembed`) or Power (`head`) models."""
    if hasattr(model, "unembed"):
        return model.unembed.weight
    if hasattr(model, "head"):
        return model.head.weight
    if hasattr(model, "readout_weight"):
        return model.readout_weight()
    raise AttributeError(f"Model {type(model).__name__} exposes no unembed/head readout weight")


def predict_logits(
    model: Any,
    x: torch.Tensor,
    loss_cfg: Optional[LossConfig] = None,
) -> torch.Tensor:
    """Return loss-consistent decision logits for evaluation, sampling, and DFT diagnostics.

    Local explanation:
        For `harmonic` loss, returns Euclidean-distance logits `-n * log(||w_c - h||_2)`
        rather than dot-product logits `W_U h` (Review #5 C3); for all other losses,
        returns standard `model(x)` logits identically.
    """
    if loss_cfg is not None and loss_cfg.name == "harmonic":
        _, aux = model(x, return_aux=True)
        return harmonic_logits(
            aux.final_hidden,
            get_readout_weight(model),
            exponent=loss_cfg.harmonic_exponent,
        )
    return model(x)


def harmonic_loss(
    final_hidden: torch.Tensor,
    readout_weight: torch.Tensor,
    targets: torch.Tensor,
    exponent: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Scale-invariant Harmonic Loss with Euclidean distance logits and HarMax.

    Local explanation:
        Computes pairwise Euclidean distances `d_i = ||w_i - x||_2` between penultimate
        representations `final_hidden` (B, D) and unembedding rows `readout_weight` (C, D),
        then evaluates `-log(d_y^{-n} / sum_j d_j^{-n}) = n * log(d_y) + logsumexp(-n * log(d_j))`.
    Global context:
        Implements Eq. (2) of Baek, Liu, Tyagi, & Tegmark (2025, arXiv:2502.01628) in
        log-space for numerical stability.
    """
    log_neg_power = harmonic_logits(final_hidden, readout_weight, exponent=exponent, eps=eps)
    return accurate_cross_entropy(log_neg_power, targets)


def r2g_repulsion_loss(
    value_vectors: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Adapted Repel-to-Grokking (R2G) reciprocal pairwise repulsion on input Values.

    Local explanation:
        Applies a random non-zero cyclic shift (guaranteed derangement: zero fixed points
        `i == perm[i]`) across the batch on attention Value vectors `V` at input/query
        positions ONLY (strictly excluding target token c), normalizes by batch size B
        so `alpha` is invariant across batch sizes, and returns `1 / (mean_dist + eps)`.
    Global context:
        Adapts Tao et al. (2026, arXiv:2612.26251 Eq. 3 & Alg. 1) per Adversarial Review #1
        R3 (fixing fixed-point collisions, batch-size scaling, and target-token leakage).
    """
    B = value_vectors.shape[0]
    if B <= 1:
        return value_vectors.new_zeros(())
    # Sample cyclic shift on CPU to avoid a CUDA-to-CPU `.item()` host stall (Review #2 M1).
    shift = int(torch.randint(1, B, (1,)).item())
    v_perm = torch.roll(value_vectors, shifts=shift, dims=0)
    # Sum L2 distances across sequence positions (a, b, =) and average over batch B.
    pos_dists = torch.linalg.vector_norm(value_vectors - v_perm, dim=-1)  # (B, T)
    mean_sum_dist = pos_dists.sum(dim=-1).mean()
    return 1.0 / (mean_sum_dist + eps)


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    cfg: LossConfig,
    aux: Optional[ForwardAux] = None,
    readout_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dispatch configured loss function uniformly for training and evaluation."""
    if cfg.name == "log1p_ce":
        return accurate_cross_entropy(logits, targets)
    if cfg.name == "stock_ce":
        return stock_cross_entropy(logits, targets)
    if cfg.name == "fp64_ce":
        return float64_cross_entropy(logits, targets)
    if cfg.name == "stablemax":
        return stablemax_cross_entropy(logits, targets)
    if cfg.name == "harmonic":
        if aux is None or readout_weight is None:
            raise ValueError("harmonic loss requires ForwardAux and readout_weight")
        return harmonic_loss(
            aux.final_hidden,
            readout_weight,
            targets,
            exponent=cfg.harmonic_exponent,
        )
    if cfg.name == "r2g":
        if aux is None:
            raise ValueError("r2g loss requires ForwardAux.value_vectors")
        base_loss = accurate_cross_entropy(logits, targets)
        return base_loss + cfg.r2g_alpha * r2g_repulsion_loss(aux.value_vectors, eps=cfg.r2g_eps)
    raise ValueError(f"Unknown loss name: {cfg.name}")
