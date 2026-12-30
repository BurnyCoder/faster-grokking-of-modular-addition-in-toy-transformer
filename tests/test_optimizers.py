"""Mathematical & upstream-fidelity unit tests for all optimizers and wrappers."""

import torch

from fastgrok.config import ModelConfig, OptimizerConfig
from fastgrok.models import build_model
from fastgrok.optimizers import (
    CautiousAdamW,
    GoMuonOptimizer,
    build_optimizer,
    inv_fourth_root_spd,
    oas_shrinkage_fp64,
    polar_factor,
)
from fastgrok.vendor.grokfast import gradfilter_ema
from fastgrok.vendor.norms import clip_weight_norms
from fastgrok.vendor.orthograd import orthogonalize_gradients_to_weights


def test_orthograd_exact_orthogonality_and_norm_preservation():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(32, 16))
    w.grad = torch.randn(32, 16)
    orig_norm = float(w.grad.norm().item())
    orthogonalize_gradients_to_weights([w], rescale=True)
    dot = abs(float((w.detach() * w.grad).sum().item()))
    assert dot < 1e-5
    assert abs(float(w.grad.norm().item()) - orig_norm) < 1e-4


def test_polar_express_matches_exact_svd_polar_factor():
    torch.manual_seed(1)
    mat = torch.randn(64, 32)
    q_svd = polar_factor(mat, method="svd")
    q_pe5 = polar_factor(mat, method="polar_express", steps=5, polar_dtype="float32")
    q_pe8 = polar_factor(mat, method="polar_express", steps=8, polar_dtype="float32")
    # At 5 steps (with 1.01 cushioning), directional alignment to exact UV^T exceeds 0.99;
    # by 8 steps, semi-orthogonality Q^T Q ~ I_32 converges within 0.03.
    cos5 = float((q_svd * q_pe5).sum().item() / (q_svd.norm().item() * q_pe5.norm().item()))
    assert cos5 > 0.99
    gram_err8 = float((q_pe8.T @ q_pe8 - torch.eye(32)).norm().item() / (32**0.5))
    assert gram_err8 < 0.03


def test_go_muon_theorem1_counterexample_and_oas_underflow_immunity():
    # Che (2026, arXiv:2608.09763 §2.2 Eq. 8) non-descent counterexample:
    # Inside-only Polar(B^{-1/2} M A^{-1/2}) has negative inner product with M (-17/sqrt(949)),
    # whereas matched map-back P_B Polar(P_B M P_A) P_A is strictly positive (Theorem 1)!
    P = torch.diag(torch.tensor([3.0, 1.0 / 3.0], dtype=torch.float32))  # A^{-1/2} = B^{-1/2}
    M = torch.tensor([[-1.0, -4.0], [-2.0, -6.0]], dtype=torch.float32)
    C = P @ M @ P
    Q = polar_factor(C, method="svd")
    assert float((M * Q).sum().item()) < 0.0  # confirms inside-only violates descent!
    D0 = P @ Q @ P
    assert float((M * D0).sum().item()) > 0.0  # confirms Theorem 1 matched map-back guarantees descent!

    # Review #1 C7: OAS float64 trace-normalization prevents float32 0/0=NaN underflow at 1e-30 scale!
    torch.manual_seed(2)
    x = torch.randn(100, 16, dtype=torch.float64)
    S = (x.T @ x) / 100.0
    S_tiny = S * 1e-30
    oas1 = oas_shrinkage_fp64(S, n_samples=100)
    oas2 = oas_shrinkage_fp64(S_tiny, n_samples=100)
    assert torch.isfinite(oas2).all()
    assert torch.allclose(oas1, oas2, atol=1e-10, rtol=1e-10)
    inv_q = inv_fourth_root_spd(oas2)
    assert torch.isfinite(inv_q).all()


def test_cautious_adamw_unscaled_weight_decay_prevents_confound():
    # With zero gradient, weight decay step must be exact (1 - lr * wd) when scale_wd=False.
    w = torch.nn.Parameter(torch.ones(10, 10))
    opt = CautiousAdamW([w], lr=0.1, weight_decay=2.0, scale_wd=False)
    w.grad = torch.zeros_like(w)
    opt.step()
    assert torch.allclose(w.detach(), torch.full_like(w, 1.0 - 0.1 * 2.0), atol=1e-6)


def test_grokfast_ema_and_row_clip_exact_upstream_math():
    torch.manual_seed(5)
    m = build_model(ModelConfig(name="nanda_1l", d_model=16, num_heads=2, num_layers=1, d_mlp=32), 20, 19, 3, torch.device("cpu"))
    x = torch.randint(0, 19, (8, 3))
    y = torch.randint(0, 19, (8,))
    loss = torch.nn.functional.cross_entropy(m(x), y)
    loss.backward()
    g0 = m.layers[0].mlp_in.weight.grad.detach().clone()
    grads = gradfilter_ema(m, grads=None, alpha=0.98, lamb=2.0)
    # On step 1, mu_1 = g0, so g_hat = g0 + 2.0 * g0 = 3.0 * g0.
    assert torch.allclose(m.layers[0].mlp_in.weight.grad, 3.0 * g0, atol=1e-6)
    assert "layers.0.mlp_in.weight" in grads

    # Per-row L2 clipping enforces ||w_row||_2 <= c on decoder layers, skipping embeddings/unembed.
    with torch.no_grad():
        m.token_embed.weight.mul_(50.0)
        m.layers[0].mlp_in.weight.mul_(50.0)
    clip_weight_norms(m, max_norm=1.5)
    assert float(m.layers[0].mlp_in.weight.norm(dim=-1).max().item()) <= 1.5 + 1e-5
    assert float(m.token_embed.weight.norm(dim=-1).max().item()) > 10.0


def test_all_registered_optimizers_step_cleanly():
    opt_names = [
        "adamw",
        "lion",
        "muon",
        "lean5",
        "normuon",
        "muon_hyperball",
        "angular_muown",
        "go_muon",
        "soap",
        "scion",
        "orthograd_adamw",
        "orthograd_sgd",
        "grokfast_ema",
        "egd_rsvd",
        "gradnorm_adamw",
        "c_adamw",
        "c_muon",
        "random_ortho",
    ]
    x = torch.randint(0, 19, (12, 3))
    y = torch.randint(0, 19, (12,))
    for name in opt_names:
        torch.manual_seed(11)
        m = build_model(
            ModelConfig(name="nanda_1l", d_model=16, num_heads=2, num_layers=1, d_mlp=32),
            vocab_size=20,
            num_classes=19,
            seq_len=3,
            device=torch.device("cpu"),
        )
        cfg = OptimizerConfig(
            name=name,  # type: ignore[arg-type]
            lr=1e-2,
            aux_lr=1e-3,
            weight_decay=0.05,
            kfac_refresh_k=2,
            row_clip_max_norm=2.0 if name in ("go_muon", "lion") else None,
            warmup_steps=0,
        )
        comp_opt = build_optimizer(m, cfg)
        for _ in range(3):
            comp_opt.zero_grad()
            comp_opt.prepare_step()
            loss = torch.nn.functional.cross_entropy(m(x), y)
            loss.backward()
            comp_opt.step()
        comp_opt.cleanup()
        for p in m.parameters():
            assert torch.isfinite(p).all(), f"Non-finite weights in optimizer={name}"
