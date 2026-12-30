"""Unit tests for stability-aware grokking metrics and orbit-safe Fourier diagnostics."""

import math

import torch
import torch.nn as nn

from fastgrok.config import TaskConfig
from fastgrok.data import build_dataset
from fastgrok.metrics import compute_fourier_diagnostics, compute_stability_metrics


def test_stability_metrics_rejects_transient_spike_and_truncation_loophole():
    # Step 100 briefly hits 0.995, collapses to 0.40 at step 200, then recovers permanently at step 400.
    history = [
        {"step": 0, "train_acc": 0.01, "test_acc": 0.01, "train_wall_s": 0.0},
        {"step": 100, "train_acc": 1.00, "test_acc": 0.995, "train_wall_s": 0.1},
        {"step": 200, "train_acc": 1.00, "test_acc": 0.400, "train_wall_s": 0.2},
        {"step": 400, "train_acc": 1.00, "test_acc": 0.996, "train_wall_s": 0.4},
        {"step": 600, "train_acc": 1.00, "test_acc": 0.998, "train_wall_s": 0.6},
        {"step": 900, "train_acc": 1.00, "test_acc": 1.000, "train_wall_s": 0.9},
    ]
    res = compute_stability_metrics(history, search_budget=500, stability_horizon=500)
    assert res["t_first_99"] == 100
    assert res["t_sustained_99"] == 400  # NOT 100!
    assert res["collapsed"] is True
    assert res["collapse_count_after_99"] == 1
    assert abs(res["post_cross_min_test_acc"] - 0.400) < 1e-6

    # Truncation check: if stability_horizon=600, max_step=900 < 400+600 -> must return None!
    res_trunc = compute_stability_metrics(history, search_budget=500, stability_horizon=600)
    assert res_trunc["t_sustained_99"] is None
    assert res_trunc["dnf_te"] is True
    assert res_trunc["dnf_tr"] is False


class _SyntheticLogitModel(nn.Module):
    """Minimal dummy model returning precomputed (p, p, p) logits for DFT unit testing."""

    def __init__(self, logits_table: torch.Tensor, p: int) -> None:
        super().__init__()
        self.logits_table = logits_table  # (p, p, p)
        self.token_embed = nn.Embedding(p + 1, 8)
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits_table[x[:, 0], x[:, 1]]


def test_orbit_safe_fourier_separates_fourier_circuit_from_lookup_memorizer():
    p = 23
    ds = build_dataset(TaskConfig(name="mod_add_nanda", modulus=p, train_fraction=0.5, split_seed=101), torch.device("cpu"))
    a = torch.arange(p).view(p, 1, 1)
    b = torch.arange(p).view(1, p, 1)
    c = torch.arange(p).view(1, 1, p)

    # 1. Pure 3-frequency Fourier addition circuit.
    logits_fourier = sum(
        torch.cos(2.0 * math.pi * k * (a + b - c) / p) for k in (2, 5, 9)
    ).to(torch.float32) * 5.0
    m_fourier = _SyntheticLogitModel(logits_fourier, p)
    diag_f = compute_fourier_diagnostics(m_fourier, ds)
    assert diag_f["family_power_share"] > 0.99
    assert diag_f["k_95"] is not None and diag_f["k_95"] <= 3
    assert diag_f["prefixes"]["k5"]["restricted_test_acc"] == 1.0

    # 2. Zero-padded lookup memorizer at alpha=0.5 has exact theoretical (k,k) power share ~alpha
    #    (M(a,b)*F*(a,b,c) = alpha*F* + noise) and uniform power across all (p-1)/2 modes (high N_eff),
    #    while a realistic memorizer with random test-pair logits has tiny family_power_share (< 0.15).
    torch.manual_seed(0)
    logits_mem_zero = torch.zeros((p, p, p), dtype=torch.float32)
    tr_a = ds.train_inputs[:, 0]
    tr_b = ds.train_inputs[:, 1]
    tr_y = ds.train_targets
    logits_mem_zero[tr_a, tr_b, tr_y] = 10.0
    diag_mz = compute_fourier_diagnostics(_SyntheticLogitModel(logits_mem_zero, p), ds)
    assert 0.35 < diag_mz["family_power_share"] < 0.65  # matches theoretical alpha = 0.50!
    assert diag_mz["family_n_eff"] > diag_f["family_n_eff"] * 2.0

    logits_mem_rand = torch.randn((p, p, p), dtype=torch.float32) * 3.0
    logits_mem_rand[tr_a, tr_b, :] = 0.0
    logits_mem_rand[tr_a, tr_b, tr_y] = 10.0
    diag_mr = compute_fourier_diagnostics(_SyntheticLogitModel(logits_mem_rand, p), ds)
    assert diag_mr["family_power_share"] < 0.25
    assert diag_mr["family_n_eff"] > diag_f["family_n_eff"] * 2.0
    assert diag_mr["prefixes"]["k5"]["restricted_test_loss"] > diag_f["prefixes"]["k5"]["restricted_test_loss"] * 5.0


def test_review2_early_stop_target_off_cadence_relapse_and_horizon_collapse():
    # R7 (C5 & M6): compute_next_verified_target must track exact off-cadence crossings,
    # reset cleanly on relapse, track recovery, return None when crossing > search_budget,
    # and compute_stability_metrics must report matched-horizon collapse stats.
    from fastgrok.trainer import compute_next_verified_target

    # Off-cadence crossing at step 110 -> target = 10,110 (not divisible by 50!).
    hist_off = [
        {"step": 0, "train_acc": 0.01, "test_acc": 0.01, "train_wall_s": 0.0},
        {"step": 110, "train_acc": 1.00, "test_acc": 0.995, "train_wall_s": 0.1},
    ]
    assert compute_next_verified_target(hist_off, search_budget=5000, stability_horizon=10000) == 10110

    # Relapse at step 200 -> None (no active unbroken >=99% streak).
    hist_relapse = hist_off + [{"step": 200, "train_acc": 1.00, "test_acc": 0.60, "train_wall_s": 0.2}]
    assert compute_next_verified_target(hist_relapse, search_budget=5000, stability_horizon=10000) is None

    # Recovery at step 410 -> target shifts to 10,410!
    hist_recov = hist_relapse + [
        {"step": 410, "train_acc": 1.00, "test_acc": 0.994, "train_wall_s": 0.4},
        {"step": 460, "train_acc": 1.00, "test_acc": 0.999, "train_wall_s": 0.5},
    ]
    assert compute_next_verified_target(hist_recov, search_budget=5000, stability_horizon=10000) == 10410

    # Crossing strictly after search_budget -> None (cannot satisfy t <= search_budget).
    hist_late = [
        {"step": 5000, "train_acc": 1.00, "test_acc": 0.50, "train_wall_s": 5.0},
        {"step": 5050, "train_acc": 1.00, "test_acc": 0.995, "train_wall_s": 5.1},
    ]
    assert compute_next_verified_target(hist_late, search_budget=5000, stability_horizon=10000) is None

    # Matched-horizon collapse metrics distinguish collapse inside [t_first_99, t_first_99 + H_min]
    # from a late collapse past the matched horizon.
    hist_mh = [
        {"step": 0, "train_acc": 0.01, "test_acc": 0.01, "train_wall_s": 0.0},
        {"step": 100, "train_acc": 1.00, "test_acc": 0.995, "train_wall_s": 0.1},
        {"step": 600, "train_acc": 1.00, "test_acc": 0.998, "train_wall_s": 0.6},
        {"step": 900, "train_acc": 1.00, "test_acc": 0.400, "train_wall_s": 0.9},
    ]
    st = compute_stability_metrics(hist_mh, search_budget=500, stability_horizon=500)
    assert st["t_sustained_99"] == 100
    assert st["horizon_collapse_count"] == 0
    assert st["horizon_min_test_acc"] >= 0.995
    assert st["collapse_count_after_99"] == 1
    assert st["collapse_episodes_after_99"] == 1


def test_review4_centered_fourier_invariance_and_episode_counting():
    """Review #4 C3/M1: class-centered Fourier share must remain invariant to common-mode logit drift,
    and collapse_episodes_after_99 must distinguish discrete episodes from total collapsed eval steps."""
    # 1. Episode counting: two consecutive <95% steps form 1 episode, recovery >=95%, then 1 more drop = 2 episodes.
    hist_ep = [
        {"step": 0, "train_acc": 0.01, "test_acc": 0.01, "train_wall_s": 0.0},
        {"step": 100, "train_acc": 1.00, "test_acc": 0.995, "train_wall_s": 0.1},
        {"step": 150, "train_acc": 1.00, "test_acc": 0.400, "train_wall_s": 0.15},
        {"step": 200, "train_acc": 1.00, "test_acc": 0.500, "train_wall_s": 0.20},
        {"step": 250, "train_acc": 1.00, "test_acc": 0.980, "train_wall_s": 0.25},
        {"step": 300, "train_acc": 1.00, "test_acc": 0.700, "train_wall_s": 0.30},
        {"step": 350, "train_acc": 1.00, "test_acc": 0.995, "train_wall_s": 0.35},
    ]
    st_ep = compute_stability_metrics(hist_ep, search_budget=500, stability_horizon=500)
    assert st_ep["collapse_count_after_99"] == 3
    assert st_ep["collapse_episodes_after_99"] == 2

    # 2. Class-centered invariance: add a huge input-dependent common-mode shift mu(a,b) broadcast across all classes c.
    #    Softmax probabilities and argmax predictions are mathematically unchanged, uncentered family_power_share
    #    drops sharply, while centered_family_power_share stays >0.99 and common_mode_power_share captures the drift!
    p = 23
    ds = build_dataset(TaskConfig(name="mod_add_nanda", modulus=p, train_fraction=0.5, split_seed=101), torch.device("cpu"))
    a = torch.arange(p).view(p, 1, 1)
    b = torch.arange(p).view(1, p, 1)
    c = torch.arange(p).view(1, 1, p)
    pure = sum(torch.cos(2.0 * math.pi * k * (a + b - c) / p) for k in (2, 5, 9)).to(torch.float32) * 5.0
    torch.manual_seed(7)
    common_drift = torch.randn((p, p, 1), dtype=torch.float32) * 25.0
    drifted = pure + common_drift
    diag = compute_fourier_diagnostics(_SyntheticLogitModel(drifted, p), ds)
    assert diag["family_power_share"] < 0.25
    assert diag["centered_family_power_share"] > 0.99
    assert diag["common_mode_power_share"] > 0.75
