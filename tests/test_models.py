"""Unit tests for canonical Transformer parameter counts, causal masking, and SDPA parity."""

import math

import torch
import torch.nn.functional as F

from fastgrok.config import ModelConfig, configure_determinism_and_precision
from fastgrok.models import CausalSelfAttention, build_model


def test_exact_canonical_parameter_counts():
    # Janati et al. (2026) bias-free Nanda 1L: exactly 226,048 params.
    m_janati = build_model(
        ModelConfig(name="nanda_1l", d_model=128, num_heads=4, num_layers=1, d_mlp=512, mlp_bias=False),
        vocab_size=114,
        num_classes=113,
        seq_len=3,
        device=torch.device("cpu"),
    )
    assert sum(p.numel() for p in m_janati.parameters()) == 226_048

    # Nanda et al. (2023) App. A with MLP biases: exactly 226,688 params.
    m_nanda = build_model(
        ModelConfig(name="nanda_1l", d_model=128, num_heads=4, num_layers=1, d_mlp=512, mlp_bias=True),
        vocab_size=114,
        num_classes=113,
        seq_len=3,
        device=torch.device("cpu"),
    )
    assert sum(p.numel() for p in m_nanda.parameters()) == 226_688

    # Power et al. (2022) / Grokfast / ClipToGrok 2L: exactly 422,784 params.
    m_power = build_model(
        ModelConfig(name="power_2l", d_model=128, num_heads=4, num_layers=2, d_mlp=512),
        vocab_size=99,
        num_classes=99,
        seq_len=4,
        device=torch.device("cpu"),
    )
    assert sum(p.numel() for p in m_power.parameters()) == 422_784


def test_causal_attention_mask_and_sdpa_numerical_parity():
    torch.manual_seed(0)
    attn = CausalSelfAttention(d_model=32, num_heads=4, bias=True)
    x = torch.randn(6, 4, 32)
    out_sdpa, _ = attn(x)

    # Compare against explicit naive causal softmax matmul.
    B, T, C = x.shape
    q, k, v = attn.qkv_proj(x).chunk(3, dim=-1)
    q = q.view(B, T, 4, 8).transpose(1, 2)
    k = k.view(B, T, 4, 8).transpose(1, 2)
    v = v.view(B, T, 4, 8).transpose(1, 2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(8)
    mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
    w = F.softmax(scores + mask, dim=-1)
    out_naive = attn.out_proj((w @ v).transpose(1, 2).contiguous().view(B, T, C))
    assert torch.allclose(out_sdpa, out_naive, atol=1e-5, rtol=1e-5)

    # Perturbing token 3 must NOT change attention output at positions 0, 1, 2.
    x2 = x.clone()
    x2[:, 3, :] += 50.0
    out2, _ = attn(x2)
    assert torch.allclose(out_sdpa[:, :3, :], out2[:, :3, :], atol=1e-6)


def test_track1a_identical_init_and_track2_sphere_init():
    cfg_1a = ModelConfig(name="nanda_1l", d_model=32, num_heads=4, num_layers=1, d_mlp=64)
    configure_determinism_and_precision(101)
    m1 = build_model(cfg_1a, 24, 23, 3, torch.device("cpu"))
    configure_determinism_and_precision(101)
    m2 = build_model(cfg_1a, 24, 23, 3, torch.device("cpu"))
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)

    # Track 2 sphere init puts all rows on exact radius c.
    cfg_t2 = ModelConfig(name="nanda_1l", d_model=32, num_heads=4, num_layers=1, d_mlp=64, init_sphere_norm=1.75)
    m_sph = build_model(cfg_t2, 24, 23, 3, torch.device("cpu"))
    for p in m_sph.parameters():
        row_norms = p.norm(dim=-1)
        assert torch.allclose(row_norms, torch.full_like(row_norms, 1.75), atol=1e-5)
