"""Unit tests for accurate log1p/softplus CE, StableMax, Harmonic, and R2G losses."""

import torch
import torch.nn.functional as F

from fastgrok.losses import (
    accurate_cross_entropy,
    float64_cross_entropy,
    harmonic_loss,
    r2g_repulsion_loss,
    stablemax_cross_entropy,
)


def test_accurate_ce_matches_fp64_and_avoids_margin_collapse():
    torch.manual_seed(7)
    B, C = 16, 113
    targets = torch.randint(0, C, (B,))

    # 1. Normal regime: exact match with float64 CE.
    logits_norm = torch.randn(B, C, requires_grad=True)
    l_acc = accurate_cross_entropy(logits_norm, targets)
    l_64 = float64_cross_entropy(logits_norm.detach(), targets)
    assert abs(float(l_acc.item()) - float(l_64.item())) < 1e-5

    # 2. Margin m = 25 (past float32 collapse at ~16, safely inside float64 precision):
    # stock float32 CE zeroes out target gradient (violating 1^T g = 0);
    # accurate_cross_entropy matches stock float64 F.cross_entropy to <1e-5!
    z_25 = torch.zeros(B, C, dtype=torch.float32)
    z_25[torch.arange(B), targets] = 25.0
    z_stock = z_25.clone().requires_grad_(True)
    l_stock = F.cross_entropy(z_stock, targets)
    g_stock = torch.autograd.grad(l_stock, z_stock)[0]
    assert float(l_stock.item()) == 0.0
    assert float(g_stock[torch.arange(B), targets].abs().max().item()) == 0.0
    assert float(g_stock.sum(dim=-1).abs().max().item()) > 0.0

    z_64 = z_25.to(torch.float64).requires_grad_(True)
    g_64 = torch.autograd.grad(F.cross_entropy(z_64, targets), z_64)[0]

    z_acc = z_25.clone().requires_grad_(True)
    l_acc_25 = accurate_cross_entropy(z_acc, targets)
    g_acc = torch.autograd.grad(l_acc_25, z_acc)[0]
    assert torch.isfinite(l_acc_25) and float(l_acc_25.item()) > 0.0
    assert float(g_acc[torch.arange(B), targets].max().item()) < 0.0
    rel_err = float((g_acc.to(torch.float64) - g_64).norm().item() / g_64.norm().item())
    assert rel_err < 1e-5
    assert float(g_acc.sum(dim=-1).abs().max().item()) * B < 1e-6

    # 3. Extreme margin m = 50 (even stock float64 F.cross_entropy collapses here!):
    # accurate_cross_entropy in float32 still matches exact closed-form analytic gradient!
    z_50 = torch.zeros(B, C, dtype=torch.float32)
    z_50[torch.arange(B), targets] = 50.0
    z_50.requires_grad_(True)
    l_50 = accurate_cross_entropy(z_50, targets)
    g_50 = torch.autograd.grad(l_50, z_50)[0]
    exp_m50 = float(torch.exp(torch.tensor(-50.0, dtype=torch.float64)).item())
    expected_non_target = exp_m50 / (1.0 + (C - 1) * exp_m50) / B
    expected_target = -(C - 1) * expected_non_target
    assert abs(float(g_50[0, targets[0]].item()) - expected_target) / abs(expected_target) < 1e-5
    assert float(g_50.sum(dim=-1).abs().max().item()) * B < 1e-6


def test_stablemax_continuity_and_extreme_logits():
    # Continuous at x = 0: s(0+) == 1.0 == s(0-).
    z_pos = torch.tensor([[1e-7, -1e-7]], dtype=torch.float64)
    z_zero = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    assert abs(float(stablemax_cross_entropy(z_pos, torch.tensor([0])).item()) - float(stablemax_cross_entropy(z_zero, torch.tensor([0])).item())) < 1e-6

    # Finite loss and gradients at extreme logits 1e4 where exp(1e4) overflows.
    z_big = torch.tensor([[1e4, -1e4, 0.0]], dtype=torch.float32, requires_grad=True)
    loss = stablemax_cross_entropy(z_big, torch.tensor([0]))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z_big.grad).all()


def test_harmonic_loss_scale_invariance():
    torch.manual_seed(3)
    h = torch.randn(8, 16, requires_grad=True)
    w = torch.randn(11, 16, requires_grad=True)
    y = torch.randint(0, 11, (8,))
    l1 = harmonic_loss(h, w, y, exponent=2.0)
    l2 = harmonic_loss(h * 7.5, w * 7.5, y, exponent=2.0)
    assert abs(float(l1.item()) - float(l2.item())) < 1e-5
    l1.backward()
    assert torch.isfinite(h.grad).all() and torch.isfinite(w.grad).all()


def test_r2g_repulsion_derangement_and_finite_grad():
    torch.manual_seed(4)
    v = torch.randn(32, 3, 16, requires_grad=True)
    loss = r2g_repulsion_loss(v)
    loss.backward()
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert torch.isfinite(v.grad).all()


def test_review2_stablemax_at_one_and_accurate_ce_cudagraph():
    # R6 (C4): StableMax must produce finite loss & grad right at logits == 1.0 (and boundary 0.0).
    z_one = torch.tensor([[1.0, 0.0, -1.0, 1.0]], dtype=torch.float32, requires_grad=True)
    loss_sm = stablemax_cross_entropy(z_one, torch.tensor([0]))
    loss_sm.backward()
    assert torch.isfinite(loss_sm)
    assert torch.isfinite(z_one.grad).all()

    # accurate_cross_entropy must capture cleanly inside CUDA CUDAGraph with zero sync / mask error!
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.manual_seed(9)
        z_static = torch.randn(32, 113, device=device, requires_grad=True)
        y_static = torch.randint(0, 113, (32,), device=device)

        # Eager reference.
        l_ref = accurate_cross_entropy(z_static, y_static)
        g_ref = torch.autograd.grad(l_ref, z_static)[0].detach().clone()

        # Side-stream warmup + CUDAGraph capture.
        z_g = z_static.detach().clone().requires_grad_(True)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                z_g.grad = None
                accurate_cross_entropy(z_g, y_static).backward()
        torch.cuda.current_stream(device=device).wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        z_g.grad = None
        with torch.cuda.graph(graph):
            l_cap = accurate_cross_entropy(z_g, y_static)
            l_cap.backward()
        graph.replay()
        torch.cuda.synchronize(device)
        assert abs(float(l_cap.item()) - float(l_ref.item())) < 1e-5
        assert torch.allclose(z_g.grad, g_ref, atol=1e-5)


def test_review5_harmonic_prediction_logits_uses_euclidean_argmin():
    """Review #5 C3: Harmonic Loss must evaluate via Euclidean argmin ||w_c - h||_2, not dot-product W_U h."""
    from fastgrok.config import LossConfig
    from fastgrok.losses import harmonic_logits, predict_logits
    from fastgrok.models import ForwardAux

    # Construct h = [1.0, 0.0], class 0 at [1.01, 0.0] (closest in L2!), class 1 at [10.0, 0.0] (largest dot product!).
    h = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    w = torch.tensor([[1.01, 0.0], [10.0, 0.0]], dtype=torch.float32)

    class _DummyHarmonicModel:
        def readout_weight(self) -> torch.Tensor:
            return w

        def __call__(self, _x: torch.Tensor, return_aux: bool = False):
            dot_lg = h @ w.T
            if return_aux:
                return dot_lg, ForwardAux(final_hidden=h, value_vectors=h.unsqueeze(1))
            return dot_lg

    dummy = _DummyHarmonicModel()
    dot_pred = int(predict_logits(dummy, torch.zeros((1, 2), dtype=torch.long), LossConfig(name="log1p_ce")).argmax(-1).item())
    harm_lg = predict_logits(dummy, torch.zeros((1, 2), dtype=torch.long), LossConfig(name="harmonic", harmonic_exponent=2.0))
    harm_pred = int(harm_lg.argmax(-1).item())
    assert dot_pred == 1  # dot-product wrongly picks large-norm class 1!
    assert harm_pred == 0  # Euclidean Harmonic argmin correctly picks closest class 0!
    assert torch.allclose(harm_lg, harmonic_logits(h, w, exponent=2.0))

    # Also verify directly on real NandaTransformer & PowerTransformer models (no attribute mismatch!).
    from fastgrok.config import ModelConfig
    from fastgrok.models import build_model

    m_nanda = build_model(ModelConfig(name="nanda_1l"), vocab_size=24, num_classes=23, seq_len=3, device=torch.device("cpu"))
    m_power = build_model(ModelConfig(name="power_2l"), vocab_size=25, num_classes=25, seq_len=4, device=torch.device("cpu"))
    assert predict_logits(m_nanda, torch.zeros((2, 3), dtype=torch.long), LossConfig(name="harmonic")).shape == (2, 23)
    assert predict_logits(m_power, torch.zeros((2, 4), dtype=torch.long), LossConfig(name="harmonic")).shape == (2, 25)
