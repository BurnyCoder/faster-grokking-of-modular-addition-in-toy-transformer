"""Per-row L2 weight norm clipping and sphere initialization (Clip to Grok).

Global context:
    Source: Vladimir Volchkov and Aviad Rivlin (2026), "Clip to Grok: Weight Norm
    Clipping for Accelerated Generalization", https://github.com/NiftyliuS/cliptogrok.
    Role in harness:
      Track 1A clipping acts after the optimizer step without sphere initialization.
      Track 2A can additionally project selected parameters at initialization.
      Track 2B instead uses separate scale and readout options.
"""

from typing import Sequence

import torch
import torch.nn as nn

# Default embedding/readout name substrings excluded from decoder-only row clipping
# across both PowerTransformer (`token_embeddings`, `head`) and NandaTransformer
# (`token_embed`, `pos_embed`, `unembed`).
DEFAULT_SKIP_PATTERNS: tuple[str, ...] = (
    "token_embeddings",
    "position_embeddings",
    "token_embed",
    "pos_embed",
    "head",
    "unembed",
)

# Upstream Clip to Grok skip patterns (https://github.com/NiftyliuS/cliptogrok/blob/main/norms.py#L35-L46):
# excludes token embeddings and readout head while including position embeddings.
UPSTREAM_SKIP_PATTERNS: tuple[str, ...] = (
    "token_embeddings",
    "token_embed",
    "head",
    "unembed",
)


@torch.no_grad()
def project_to_sphere(
    model: nn.Module,
    max_norm: float = 2.0,
    norm_patterns: Sequence[str] = ("token_embeddings", "ln_f", "head"),
    eps: float = 1e-8,
) -> None:
    """One-time Track 2 initialization scaling matched parameter rows to norm `max_norm`.

    Local explanation:
        Normalizes every row (last dimension) of each matched parameter tensor onto
        the sphere of radius `max_norm` for norms at or above `eps`.
        Zero rows stay zero and smaller norms use the clamped denominator.
    Global context:
        Matches Algorithm 1 (`project_to_sphere`) of Volchkov & Rivlin (`NiftyliuS/cliptogrok`).
        Pass `norm_patterns=("*",)` for shallow `all` init or boundary names for `edge_ln`.
    """
    for name, param in model.named_parameters():
        if "*" in norm_patterns or any(pat in name for pat in norm_patterns):
            # Compute per-row L2 norm along last dimension and scale using the upstream norm floor.
            norm = param.norm(dim=-1, keepdim=True).clamp(min=eps)
            param.mul_(max_norm / norm)


@torch.no_grad()
def clip_weight_norms(
    model: nn.Module,
    max_norm: float = 2.0,
    skip_patterns: Sequence[str] = DEFAULT_SKIP_PATTERNS,
    clip_1d: bool = False,
    eps: float = 1e-8,
) -> None:
    """Post-step projection of decoder weight rows onto the L2 ball of radius `max_norm`.

    Local explanation:
        For every eligible parameter not matching `skip_patterns`, replaces each row `w_row`
        with `w_row * min(1, max_norm / ||w_row||_2)` in-place; rows already inside
        the ball remain unchanged.
        When `clip_1d=False` (Track 1A default), 1D parameters (LayerNorm gains & biases)
        are left unclipped. With clip_1d=True the default skip list still excludes
        position embeddings, unlike the upstream mask.
    Global context:
        See https://github.com/NiftyliuS/cliptogrok/blob/main/norms.py#L35-L46.
    """
    if max_norm <= 0.0:
        return
    for name, param in model.named_parameters():
        if any(pat in name for pat in skip_patterns):
            continue
        if not clip_1d and param.ndim < 2:
            continue
        # Project rows exceeding max_norm back onto the L2 ball of radius max_norm.
        norm = param.norm(dim=-1, keepdim=True).clamp(min=eps)
        param.mul_(torch.clamp(norm, max=max_norm) / norm)
