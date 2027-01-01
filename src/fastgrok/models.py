"""Toy Transformer architectures for modular-addition grokking.

Global context:
    The historical architectures are:
      1. `NandaTransformer`: 1-layer causal ReLU decoder, no LayerNorm, bias-free
         projections (226,048 params for p=113, matching Janati et al. 2026
         arXiv:2608.07436 / `Na00s/muon-grokking`, inspired by Nanda et al. 2023).
      2. `PowerTransformer`: 2-layer Pre-LN causal GELU decoder (422,784 params for
         p=97). Its attention residual differs from both the original post-LN
         Power model and the Grokfast block. See reports/reviews/method-fidelity.md.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastgrok.config import ModelConfig
from fastgrok.vendor.norms import project_to_sphere


def state_dict_sha256(model: nn.Module) -> str:
    """Compute a deterministic SHA-256 digest of all model parameter tensors.

    Local explanation:
        Iterates over `model.state_dict()` in sorted key order, hashing each key name,
        tensor shape, dtype string, and raw contiguous CPU bytes so paired Track 1A arms
        within a seed can cryptographically verify identical initialization `W_0`.
    """
    h = hashlib.sha256()
    for name in sorted(model.state_dict().keys()):
        tensor = model.state_dict()[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(b"\0")
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(b"\0")
        h.update(tensor.numpy().tobytes())
        h.update(b"\0")
    return h.hexdigest()


def _sinusoidal_position_encoding(context_len: int, d_model: int) -> torch.Tensor:
    """Fixed sinusoidal positional encoding matching `openai/grok/transformer.py`.

    Global context:
        Source: https://github.com/openai/grok/blob/3d64b1d8c1d595dd8ebdb7771998823f1b14c7b3/grok/transformer.py#L292-L307
    """
    rows = []
    for pos in range(context_len):
        row = [
            math.sin(pos / (10000.0 ** (i / d_model)))
            if i % 2 == 0
            else math.cos(pos / (10000.0 ** ((i - 1) / d_model)))
            for i in range(d_model)
        ]
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float32)


def _unit_sphere_project(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Project hidden vectors onto the unit L2 sphere (Track 2 Yildirim 2603.05228 Eq. 3)."""
    return x / x.norm(dim=-1, keepdim=True).clamp(min=eps)


@dataclass
class ForwardAux:
    """Optional intermediate activations exposed for R2G loss and linear probes."""

    final_hidden: torch.Tensor  # (B, d_model) representation at final token position
    value_vectors: torch.Tensor  # (B, T, d_model) attention Value vectors from layer 0


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using PyTorch SDPA.

    Local explanation:
        Projects input `(B, T, C)` via fused `qkv_proj` into `(q, k, v)`, runs causal
        scaled dot-product attention (`F.scaled_dot_product_attention(..., is_causal=True)`),
        and applies `out_proj`. Exposes `v` on request for R2G repulsion loss.
    Global context:
        The layer passes a causal flag. PyTorch selects a backend, so allocations
        and rounding can differ from explicit masked softmax attention.
        https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html
    """

    def __init__(self, d_model: int, num_heads: int, bias: bool = False, mha_init: bool = False) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        if mha_init:
            # Use upstream RNG order, Xavier QKV and zero attention biases.
            # The meta module consumes no random draws and retains Linear hooks.
            # https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/activation.py
            ref = nn.MultiheadAttention(d_model, num_heads, bias=bias)
            self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=bias, device="meta")
            self.qkv_proj.weight = ref.in_proj_weight
            self.qkv_proj.bias = ref.in_proj_bias
            self.out_proj = ref.out_proj
        else:
            self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=bias)
            self.out_proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        return_v: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, C = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        v_flat = v if return_v else None
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v_h = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        # Causal attention restricts each query to its own and earlier positions.
        attn_out = F.scaled_dot_product_attention(q, k, v_h, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(attn_out), v_flat


class NandaBlock(nn.Module):
    """Unnormalized causal Transformer block (Nanda 2023 / Janati 2026)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_mlp: int,
        mlp_bias: bool = False,
        spherical_residuals: bool = False,
    ) -> None:
        super().__init__()
        self.spherical_residuals = spherical_residuals
        self.attn = CausalSelfAttention(d_model, num_heads, bias=False)
        self.mlp_in = nn.Linear(d_model, d_mlp, bias=mlp_bias)
        self.mlp_out = nn.Linear(d_mlp, d_model, bias=mlp_bias)

    def forward(
        self,
        x: torch.Tensor,
        return_v: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        h_in = _unit_sphere_project(x) if self.spherical_residuals else x
        a, v_flat = self.attn(h_in, return_v=return_v)
        x = h_in + a
        if self.spherical_residuals:
            x = _unit_sphere_project(x)
        m = self.mlp_out(F.relu(self.mlp_in(x)))
        x = x + m
        if self.spherical_residuals:
            x = _unit_sphere_project(x)
        return x, v_flat


class NandaTransformer(nn.Module):
    """1-layer unnormalized causal ReLU Transformer (Nanda 2023 / Janati 2026).

    Global context:
        With `d_model=128, num_heads=4, num_layers=1, d_mlp=512, mlp_bias=False`,
        `vocab_size=114, num_classes=113, seq_len=3`, total parameter count is exactly
        226,048 matching Janati et al. (https://arxiv.org/pdf/2608.07436 Appendix A).
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        seq_len: int,
        cfg: ModelConfig,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.seq_len = seq_len
        self.token_embed = nn.Embedding(vocab_size, cfg.d_model)
        self.pos_embed = nn.Embedding(seq_len, cfg.d_model)
        self.layers = nn.ModuleList(
            [
                NandaBlock(
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    d_mlp=cfg.d_mlp,
                    mlp_bias=cfg.mlp_bias,
                    spherical_residuals=cfg.spherical_residuals,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.unembed = nn.Linear(cfg.d_model, num_classes, bias=False)
        self.register_buffer("positions", torch.arange(seq_len, dtype=torch.long), persistent=False)

    def hidden_matrix_modules(self) -> list[nn.Linear]:
        """Return hidden 2D linear modules eligible for Muon / Go-MUON updates."""
        mods: list[nn.Linear] = []
        for layer in self.layers:
            mods.extend([layer.attn.qkv_proj, layer.attn.out_proj, layer.mlp_in, layer.mlp_out])
        return mods

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ForwardAux]:
        # Embed tokens + learned positions: (B, T, d_model).
        h = self.token_embed(x) + self.pos_embed(self.positions[: x.shape[1]]).unsqueeze(0)
        v0: Optional[torch.Tensor] = None
        for idx, layer in enumerate(self.layers):
            h, v = layer(h, return_v=(return_aux and idx == 0))
            if idx == 0:
                v0 = v
        # Read out final token position (the '=' token).
        final_h = h[:, -1, :]
        if self.cfg.normalized_readout:
            # Cosine readout follows the unnumbered logits equation after Yıldırım Eq. 5.
            h_norm = _unit_sphere_project(final_h)
            w_norm = _unit_sphere_project(self.unembed.weight)
            logits = self.cfg.readout_tau * F.linear(h_norm, w_norm)
        else:
            logits = self.unembed(final_h)
        if return_aux:
            assert v0 is not None
            return logits, ForwardAux(final_hidden=final_h, value_vectors=v0)
        return logits


class PowerBlock(nn.Module):
    """Historical pre-LN block, Grokfast normalized-skip block, or OpenAI post-LN block."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_mlp: int,
        spherical_residuals: bool = False,
        power_architecture: str = "local_preln",
    ) -> None:
        super().__init__()
        self.spherical_residuals = spherical_residuals
        if power_architecture not in ("local_preln", "grokfast", "openai_postln"):
            raise ValueError(f"Unknown power_architecture={power_architecture}")
        self.power_architecture = power_architecture
        self.grokfast = power_architecture == "grokfast"
        self.openai_postln = power_architecture == "openai_postln"
        if (self.grokfast or self.openai_postln) and spherical_residuals:
            raise ValueError(f"The {power_architecture} block requires LayerNorm")
        if not spherical_residuals:
            self.ln_1 = nn.LayerNorm(d_model)
            self.ln_2 = nn.LayerNorm(d_model)
        else:
            self.ln_1 = None
            self.ln_2 = None
        self.attn = CausalSelfAttention(
            d_model, num_heads, bias=True, mha_init=(self.grokfast or self.openai_postln)
        )
        self.mlp_in = nn.Linear(d_model, d_mlp, bias=True)
        self.mlp_out = nn.Linear(d_mlp, d_model, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        return_v: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.spherical_residuals:
            h_in = _unit_sphere_project(x)
            a, v_flat = self.attn(h_in, return_v=return_v)
            x = _unit_sphere_project(h_in + a)
            m = self.mlp_out(F.gelu(self.mlp_in(x)))
            x = _unit_sphere_project(x + m)
            return x, v_flat
        assert self.ln_1 is not None and self.ln_2 is not None
        if self.openai_postln:
            # Post-LN decoder block matching openai/grok/transformer.py DecoderBlock (ReLU FFN).
            # https://github.com/openai/grok/blob/3d64b1d8c1d595dd8ebdb7771998823f1b14c7b3/grok/transformer.py#L201-L236
            a, v_flat = self.attn(x, return_v=return_v)
            x = self.ln_1(x + a)
            m = self.mlp_out(F.relu(self.mlp_in(x)))
            x = self.ln_2(x + m)
            return x, v_flat
        # https://github.com/ironjr/grokfast/blob/93b2248e351d4bb9e4dda8ac32a6999b8970404b/main.py#L38-L42
        h = self.ln_1(x)
        a, v_flat = self.attn(h, return_v=return_v)
        x = (h if self.grokfast else x) + a
        x = x + self.mlp_out(F.gelu(self.mlp_in(self.ln_2(x))))
        return x, v_flat


class PowerTransformer(nn.Module):
    """Power-style causal decoder with explicit residual & positional convention.

    Global context:
        - `local_preln`: archived v1 block `x + A(LN(x))`, learned positions (422,784 params for p=97).
        - `grokfast`: `LN(x) + A(LN(x))` with MHA init matching `ironjr/grokfast` & `NiftyliuS/cliptogrok`.
        - `openai_postln`: `LN(x + A(x))`, ReLU FFN, fixed sinusoidal positions, no extra `ln_f`
          matching `openai/grok/transformer.py`.
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        seq_len: int,
        cfg: ModelConfig,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.seq_len = seq_len
        self.token_embeddings = nn.Embedding(vocab_size, cfg.d_model)
        self.openai_postln = cfg.power_architecture == "openai_postln"
        if self.openai_postln:
            self.position_embeddings = None
            self.register_buffer(
                "sinusoidal_pos",
                _sinusoidal_position_encoding(seq_len + 1, cfg.d_model),
                persistent=False,
            )
        else:
            # Allocate seq_len + 1 (5) positions matching upstream Decoder(seq_len=5) exact param count.
            self.position_embeddings = nn.Embedding(seq_len + 1, cfg.d_model)
            self.register_buffer("sinusoidal_pos", None, persistent=False)
        self.layers = nn.ModuleList(
            [
                PowerBlock(
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    d_mlp=cfg.d_mlp,
                    spherical_residuals=cfg.spherical_residuals,
                    power_architecture=cfg.power_architecture,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.ln_f = (
            None if (cfg.spherical_residuals or self.openai_postln) else nn.LayerNorm(cfg.d_model)
        )
        self.head = nn.Linear(cfg.d_model, num_classes, bias=False)
        self.register_buffer("positions", torch.arange(seq_len, dtype=torch.long), persistent=False)

    def hidden_matrix_modules(self) -> list[nn.Linear]:
        """Return hidden 2D linear modules eligible for Muon / Go-MUON updates."""
        mods: list[nn.Linear] = []
        for layer in self.layers:
            mods.extend([layer.attn.qkv_proj, layer.attn.out_proj, layer.mlp_in, layer.mlp_out])
        return mods

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ForwardAux]:
        if self.openai_postln:
            assert self.sinusoidal_pos is not None
            h = self.token_embeddings(x) + self.sinusoidal_pos[: x.shape[1]].unsqueeze(0)
        else:
            assert self.position_embeddings is not None
            h = self.token_embeddings(x) + self.position_embeddings(
                self.positions[: x.shape[1]]
            ).unsqueeze(0)
        v0: Optional[torch.Tensor] = None
        for idx, layer in enumerate(self.layers):
            h, v = layer(h, return_v=(return_aux and idx == 0))
            if idx == 0:
                v0 = v
        if self.cfg.spherical_residuals:
            final_h = _unit_sphere_project(h[:, -1, :])
        elif self.ln_f is not None:
            final_h = self.ln_f(h[:, -1, :])
        else:
            final_h = h[:, -1, :]
        if self.cfg.normalized_readout:
            h_norm = _unit_sphere_project(final_h)
            w_norm = _unit_sphere_project(self.head.weight)
            logits = self.cfg.readout_tau * F.linear(h_norm, w_norm)
        else:
            logits = self.head(final_h)
        if return_aux:
            assert v0 is not None
            return logits, ForwardAux(final_hidden=final_h, value_vectors=v0)
        return logits


def build_model(
    cfg: ModelConfig,
    vocab_size: int,
    num_classes: int,
    seq_len: int,
    device: torch.device,
) -> nn.Module:
    """Instantiate the selected Transformer and apply optional Track 2 init transforms.

    Local explanation:
        Constructs the transformer on the default device before transferring it.
        For matched initial weights, use the same seed, model, construction order,
        and optimizer options that preserve the initial parameters.
    Global context:
        Isolates `init_embed_scale` (Hampton et al. 2611.03156 Table 2) and
        `init_sphere_norm` (Volchkov & Rivlin `cliptogrok` Algorithm 1). The caller
        selects a compatible experimental track.
    """
    if cfg.name == "nanda_1l":
        model: nn.Module = NandaTransformer(vocab_size, num_classes, seq_len, cfg)
    elif cfg.name == "power_2l":
        model = PowerTransformer(vocab_size, num_classes, seq_len, cfg)
    else:
        raise ValueError(f"Unknown model name: {cfg.name}")

    # Track 2 optional embedding init scaling (1/16 in Hampton et al. 2611.03156).
    if cfg.init_embed_scale != 1.0:
        with torch.no_grad():
            # https://arxiv.org/pdf/2611.03156 Table 2 scales both input tables.
            for module in model.modules():
                if isinstance(module, nn.Embedding):
                    module.weight.mul_(cfg.init_embed_scale)
            if cfg.scale_readout_with_embeddings:
                readout = model.unembed if isinstance(model, NandaTransformer) else model.head
                readout.weight.mul_(cfg.init_embed_scale)

    # Track 2 optional sphere projection initialization (cliptogrok Algorithm 1).
    if cfg.init_sphere_norm is not None and cfg.init_sphere_norm > 0.0:
        pattern_map = {
            "all": ("*",),
            "edge": ("token_embeddings", "token_embed", "head", "unembed"),
            "edge_ln": ("token_embeddings", "token_embed", "ln_f", "head", "unembed"),
        }
        project_to_sphere(model, max_norm=cfg.init_sphere_norm, norm_patterns=pattern_map[cfg.init_sphere_pattern])

    return model.to(device)
