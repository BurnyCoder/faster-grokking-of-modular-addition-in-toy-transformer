"""Campaign v2 method, architecture, optimizer ablation, mechanistic, and statistical tests."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fastgrok.config import ModelConfig, OptimizerConfig, TaskConfig
from fastgrok.data import build_dataset
from fastgrok.metrics import compute_causal_fourier_interventions, compute_stability_metrics
from fastgrok.models import build_model
from fastgrok.optimizers import (
    CautiousMuon,
    GoMuonOptimizer,
    RandomOrthogonalControlOptimizer,
    build_optimizer,
    oas_shrinkage_fp64,
    polar_factor,
)
from fastgrok.stats import (
    apply_holm_bonferroni,
    evaluate_h1_conjunctive,
    paired_collapse_contrast,
    paired_speed_contrast,
)


def test_openai_postln_forward_matches_explicit_reference():
    """Verify PowerTransformer(power_architecture='openai_postln') matches openai/grok equations."""
    torch.manual_seed(7)
    cfg = ModelConfig(
        name="power_2l", d_model=16, num_heads=4, num_layers=2, d_mlp=32, power_architecture="openai_postln"
    )
    model = build_model(cfg, vocab_size=19, num_classes=19, seq_len=4, device=torch.device("cpu"))
    assert model.position_embeddings is None
    assert model.ln_f is None
    assert model.sinusoidal_pos is not None

    x = torch.tensor([[1, 18, 2, 17], [5, 18, 9, 17]], dtype=torch.long)
    out = model(x)

    # Explicit reference forward matching openai/grok/transformer.py DecoderBlock.
    with torch.no_grad():
        h = model.token_embeddings(x) + model.sinusoidal_pos[:4].unsqueeze(0)
        for layer in model.layers:
            a, _ = layer.attn(h)
            h = layer.ln_1(h + a)
            m = layer.mlp_out(F.relu(layer.mlp_in(h)))
            h = layer.ln_2(h + m)
        expected = model.head(h[:, -1, :])
    assert torch.allclose(out, expected, atol=1e-6)


def test_go_muon_trace_preserving_che_ema_handles_tiny_gradients():
    """Che-faithful `pre_normalize_b=False` weights steps by trace without float64 underflow."""
    torch.manual_seed(11)
    lin = nn.Linear(8, 6, bias=False)
    opt = GoMuonOptimizer([lin], lr=0.05, refresh_k=1, beta_b=0.5, pre_normalize_b=False)

    # Step 1: O(1) gradient; Step 2: tiny 1e-20 gradient (would underflow in float32).
    x = torch.randn(4, 8)
    y1 = lin(x)
    y1.sum().backward()
    opt.step()
    b_step1 = opt.state[lin.weight]["B_bar"].clone()
    assert b_step1.dtype == torch.float64
    assert torch.trace(b_step1) > 0

    opt.zero_grad()
    y2 = lin(x)
    (y2.sum() * 1e-20).backward()
    opt.step()
    b_step2 = opt.state[lin.weight]["B_bar"].clone()
    assert torch.isfinite(b_step2).all()
    # Since step 2 trace is ~1e-40 smaller, B_bar should decay by beta_b = 0.5 rather than resetting to trace d!
    assert torch.allclose(b_step2, 0.5 * b_step1, rtol=1e-6, atol=1e-12)
    opt.remove_hooks()

    # Check OAS preserve_trace property directly.
    cov = torch.eye(4, dtype=torch.float64) * 3.5
    shrunk = oas_shrinkage_fp64(cov, n_samples=16, preserve_trace=True)
    assert abs(float(torch.trace(shrunk).item()) - 14.0) < 1e-10


def test_angular_muown_radial_wd_override_and_radial_warmup():
    """Isolating shrinkage and warmup in AngularMuown works cleanly."""
    torch.manual_seed(3)
    m = build_model(
        ModelConfig(name="nanda_1l", d_model=16, num_heads=2, num_layers=1, d_mlp=32),
        vocab_size=18, num_classes=17, seq_len=3, device=torch.device("cpu"),
    )
    cfg = OptimizerConfig(
        name="angular_muown", lr=0.10, aux_lr=4e-3, weight_decay=0.50,
        angular_radial_wd=12.5, angular_warmup_radial=True, warmup_steps=10,
    )
    comp = build_optimizer(m, cfg)
    ang_opt = comp.optimizers[0]
    assert ang_opt.param_groups[0]["radial_weight_decay"] == 12.5
    x = torch.randint(0, 17, (8, 3))
    y = torch.randint(0, 17, (8,))
    F.cross_entropy(m(x), y).backward()
    comp.step()
    # After step 0 (factor = 1/10), BOTH lr and radial_lr must be scaled by 0.1.
    assert abs(ang_opt.param_groups[0]["lr"] - 0.01) < 1e-12
    assert abs(ang_opt.param_groups[0]["radial_lr"] - 4e-4) < 1e-12


def test_cautious_muon_frobenius_match_and_none_modes():
    """Verify CautiousMuon isolates sign masking from Frobenius norm inflation."""
    torch.manual_seed(5)
    w_init = torch.randn(8, 12)
    g = torch.randn(8, 12)
    u = polar_factor(g, method="polar_express", steps=5)
    aspect = math.sqrt(max(1.0, 8.0 / 12.0))

    p_frob = nn.Parameter(w_init.clone())
    p_frob.grad = g.clone()
    opt_frob = CautiousMuon([p_frob], lr=0.1, momentum=0.0, weight_decay=0.0, nesterov=False, cautious_rescale="frobenius_match")
    opt_frob.step()
    delta_frob = (w_init - p_frob.detach()) / (0.1 * aspect)
    assert abs(float(delta_frob.norm()) - float(u.norm())) < 1e-5

    p_none = nn.Parameter(w_init.clone())
    p_none.grad = g.clone()
    opt_none = CautiousMuon([p_none], lr=0.1, momentum=0.0, weight_decay=0.0, nesterov=False, cautious_rescale="none")
    opt_none.step()
    delta_none = (w_init - p_none.detach()) / (0.1 * aspect)
    assert float(delta_none.norm()) <= float(u.norm()) + 1e-6


def test_random_ortho_haar_correction_produces_orthogonal_balanced_signs():
    """Mezzadri (2007) QR sign correction yields orthogonal updates with balanced diagonal signs."""
    torch.manual_seed(42)
    p = nn.Parameter(torch.zeros(16, 16))
    opt = RandomOrthogonalControlOptimizer([p], lr=1.0, weight_decay=0.0, haar_correct=True)
    diag_signs = []
    for _ in range(60):
        p.data.zero_()
        p.grad = torch.ones_like(p)
        opt.step()
        q = -p.detach()
        assert torch.allclose(q.T @ q, torch.eye(16), atol=1e-5)
        diag_signs.append(float((q.diagonal() > 0).float().mean().item()))
    mean_pos = sum(diag_signs) / len(diag_signs)
    # Without Mezzadri correction, raw QR tends to bias signs; Haar-uniform mean is ~0.50.
    assert 0.35 < mean_pos < 0.65


def test_upstream_clip_mask_includes_position_embeddings():
    """row_clip_skip_pos=False matches upstream cliptogrok by clipping position_embeddings."""
    torch.manual_seed(9)
    m = build_model(
        ModelConfig(name="power_2l", d_model=16, num_heads=2, num_layers=1, d_mlp=32),
        vocab_size=15, num_classes=15, seq_len=4, device=torch.device("cpu"),
    )
    with torch.no_grad():
        m.position_embeddings.weight.fill_(5.0)
        m.token_embeddings.weight.fill_(5.0)
    comp = build_optimizer(
        m, OptimizerConfig(name="adamw", lr=0.0, weight_decay=0.0, row_clip_max_norm=1.5, row_clip_skip_pos=False)
    )
    comp.step()
    assert float(m.position_embeddings.weight.detach().norm(dim=-1).max()) <= 1.5 + 1e-5
    assert float(m.token_embeddings.weight.detach().norm(dim=-1).min()) > 5.0  # Token embeddings stay skipped


def test_causal_fourier_interventions_distinguish_true_circuit_from_random_modes():
    """Removing true sum frequencies collapses accuracy whereas removing random modes preserves it."""
    p = 17
    ds = build_dataset(
        TaskConfig(name="mod_add_nanda", modulus=p, train_fraction=0.30, split_seed=101),
        device=torch.device("cpu"),
    )

    class _ExactTwoFreqModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = x[:, 0].double()
            b = x[:, 1].double()
            c = torch.arange(p, dtype=torch.float64).unsqueeze(0)
            s = (a + b).unsqueeze(1)
            # True modular addition encoded cleanly in frequencies k=1 and k=3 only.
            logits = 3.0 * torch.cos(2 * math.pi * 1 * (s - c) / p) + 2.5 * torch.cos(2 * math.pi * 3 * (s - c) / p)
            return logits.float()

    res = compute_causal_fourier_interventions(_ExactTwoFreqModel(), ds, fixed_freqs=[1, 3], n_random_controls=15)
    assert res["applicable"] is True
    assert res["baseline"]["test_acc"] == 1.0
    assert res["restricted"]["test_acc"] == 1.0
    assert res["excluded"]["test_acc"] < 0.20
    assert res["random_excluded_test_acc_mean"] == 1.0
    assert res["causal_specificity_acc_gap"] > 0.80


def _fake_run(seed: int, t_s99, *, t_f99=None, collapsed=False, w_s99=None, w_ver=None, init_h="aaa", split_h="bbb", fail=False):
    if fail:
        return {
            "status": "numerical_failure",
            "config": {"train": {"seed": seed}},
            "provenance": {"init_weight_sha256": init_h, "split_indices_sha256": split_h},
        }
    return {
        "config": {"train": {"seed": seed}},
        "provenance": {"init_weight_sha256": init_h, "split_indices_sha256": split_h},
        "total_train_wall_s": 100.0,
        "stability": {
            "t_train_99": 50,
            "t_first_99": t_s99 if t_f99 is None else t_f99,
            "t_sustained_99": t_s99,
            "w_sustained_99": w_s99 if w_s99 is not None else (None if t_s99 is None else t_s99 * 0.02),
            "w_verified_99": w_ver if w_ver is not None else (None if t_s99 is None else t_s99 * 0.02 + 10.0),
            "end_to_end_w_verified_99": None if t_s99 is None else t_s99 * 0.025 + 12.0,
            "collapsed": collapsed,
            "dnf_tr": False,
        },
    }


def test_stats_wilcoxon_holm_mcnemar_and_provenance_enforcement():
    """Verify paired Wilcoxon, Holm, median-ratio CI, conjunctive H1, McNemar H2, and hash checks."""
    cand = [_fake_run(s, 400 + 5 * s) for s in range(20)]
    base = [_fake_run(s, 1000 + 10 * s) for s in range(20)]
    res = paired_speed_contrast(cand, base, search_budget=10_000, label="cand_vs_base", n_boot=2_000)
    assert res["wins_cand"] == 20
    assert res["wilcoxon_p"] < 1e-5
    assert res["median_ratio"]["point"] < 0.50
    assert res["meets_20pct_point"] is True
    assert res["meets_20pct_upper_ci"] is True

    holm_list = apply_holm_bonferroni([res, {**res, "wilcoxon_p": 0.04}])
    assert holm_list[0]["holm_p"] < 1e-4
    assert abs(holm_list[1]["holm_p"] - 0.04) < 1e-12
    h1 = evaluate_h1_conjunctive(holm_list[0])
    assert h1["confirmed"] is True

    # Hash mismatch must raise loudly.
    bad_base = [_fake_run(s, 1000, init_h="DIFFERENT" if s == 0 else "aaa") for s in range(20)]
    with pytest.raises(ValueError, match="init_weight_sha256 mismatch"):
        paired_speed_contrast(cand, bad_base, search_budget=10_000)

    # Censored median (>=50% DNF) must return median_ratio.point == None rather than dividing by budget+1.
    mostly_dnf = [_fake_run(s, None if s < 12 else 900) for s in range(20)]
    cens = paired_speed_contrast(cand, mostly_dnf, search_budget=10_000, n_boot=500)
    assert cens["base_summary"]["median_censored"] is True
    assert cens["median_ratio"]["point"] is None

    # Exact McNemar H2 test on paired collapse / retention outcomes.
    treat_h2 = [_fake_run(s, 500, collapsed=False) for s in range(20)]
    ctrl_h2 = [_fake_run(s, None if s < 12 else 500, t_f99=480, collapsed=(s < 12)) for s in range(20)]
    h2 = paired_collapse_contrast(treat_h2, ctrl_h2, search_budget=10_000)
    assert h2["retained_success"]["a_only"] == 12
    assert h2["retained_success"]["b_only"] == 0
    assert h2["retained_success"]["mcnemar_exact_p"] < 0.001
    assert h2["post_cross_collapse"]["b_only"] == 12
    assert h2["post_cross_collapse"]["mcnemar_exact_p"] < 0.001


def test_compute_stability_metrics_records_verified_clocks_and_outcome_categories():
    history = [
        {"step": 0, "train_acc": 0.01, "test_acc": 0.01, "train_wall_s": 0.0, "end_to_end_wall_s": 0.0},
        {"step": 50, "train_acc": 1.0, "test_acc": 0.50, "train_wall_s": 1.0, "end_to_end_wall_s": 1.2},
        {"step": 100, "train_acc": 1.0, "test_acc": 0.995, "train_wall_s": 2.0, "end_to_end_wall_s": 2.5},
        {"step": 600, "train_acc": 1.0, "test_acc": 0.998, "train_wall_s": 12.0, "end_to_end_wall_s": 15.0},
    ]
    stab = compute_stability_metrics(history, search_budget=500, stability_horizon=500)
    assert stab["t_sustained_99"] == 100
    assert stab["t_verified_99"] == 600
    assert stab["w_sustained_99"] == 2.0
    assert stab["w_verified_99"] == 12.0
    assert stab["end_to_end_w_sustained_99"] == 2.5
    assert stab["end_to_end_w_verified_99"] == 15.0
    assert stab["outcome_category"] == "qualified_no_collapse"
