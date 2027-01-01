"""Observed stability windows, two-dimensional Fourier diagnostics and linear probes.

Global context:
    Implements selected metrics from `reports/preregistration.md` §4:
      - No-truncation sustained grokking (`T_sustained_99`, `T_sustained_95`) requiring
        `t <= search_budget` and every eval in `[t, t + H_min]` above threshold.
      - Explicit DNF separation (`dnf_tr` vs `dnf_te`), post-crossing min accuracy,
        count of evaluations below 95% after crossing 99%, and capped time per run.
        Computing a restricted mean requires aggregation across runs.
      - Fourier diagnostics (Janati et al., 2026, https://arxiv.org/pdf/2608.07436v2 §5/App. K;
        Wang, 2026, arXiv:2607.20512 §4): task-aligned `(k, k)` addition-family non-constant
        power share, adaptive `K_95`, multi-prefix restricted/excluded loss (`K in {5, 10, 20}`),
        and explicitly disambiguated IPR concentration (`sum q_i^2`) vs. effective mode count
        (`N_eff = 1 / sum q_i^2`).
      - Weight & update geometry: RMS weight norm, max spectral norm, effective singular rank,
        radial NLM cosine alignment `cos(G, W)`, and float32 stock-CE zero-sum error `|1^T g|`.
      - Local training-only float64 linear probe for selected drops in accuracy.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fastgrok.config import LossConfig, ModelConfig, OptimizerConfig
from fastgrok.data import DatasetBundle
from fastgrok.losses import (
    accurate_cross_entropy,
    float64_cross_entropy,
    predict_logits,
    stablemax_cross_entropy,
    stock_cross_entropy,
)


def require_finite(values: torch.Tensor, label: str) -> None:
    """Reject invalid scores before argmax or decomposition can hide a failure.

    https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html
    """
    if not torch.isfinite(values.detach()).all().item():
        raise FloatingPointError(f"Nonfinite {label}")


def invalid_evaluation_index(history: list[dict[str, Any]]) -> Optional[int]:
    """Also recognize historical records where argmax hid nonfinite loss values."""
    for i, observation in enumerate(history):
        if any(isinstance(v, float) and not math.isfinite(v) for v in observation.values()):
            return i
    return None


def compute_stability_metrics(
    eval_history: list[dict[str, Any]],
    search_budget: int,
    stability_horizon: int,
    *,
    first_train_99_step: Optional[int] = None,
) -> dict[str, Any]:
    """Compute first-crossing, no-truncation sustained grokking, collapse, and DNF metrics.

    Local explanation:
        Scans sorted `(step, train_acc, test_acc, train_wall_s)` records. A step `t <= search_budget`
        is accepted as `T_sustained_99` (resp. 95) iff `test_acc >= 0.99` (resp. 0.95) at `t`,
        the run actually evaluated at least up to `t + stability_horizon`, AND every evaluation
        in `[t, t + stability_horizon]` stayed at or above the threshold.
    Global context:
        Prevents both transient-spike exploitation (Wang 2607.20512) and end-of-budget
        truncation loopholes (Adversarial Review #1 C3).
    """
    if search_budget < 0 or stability_horizon < 0:
        raise ValueError("Budgets must be nonnegative")
    invalid = invalid_evaluation_index(eval_history)
    if invalid is not None:
        raise ValueError(f"Nonfinite evaluation at step {eval_history[invalid]['step']}")
    if not eval_history:
        return {
            "t_train_99": None,
            "t_first_95": None,
            "t_first_99": None,
            "t_sustained_95": None,
            "t_sustained_99": None,
            "t_verified_95": None,
            "t_verified_99": None,
            "w_sustained_95": None,
            "w_sustained_99": None,
            "w_verified_95": None,
            "w_verified_99": None,
            "end_to_end_w_sustained_99": None,
            "end_to_end_w_verified_99": None,
            "w_first_99": None,
            "delay_99": None,
            "post_cross_min_test_acc": None,
            "collapse_count_after_99": 0,
            "collapsed": False,
            "dnf_tr": True,
            "dnf_te": False,
            "outcome_category": "never_memorized",
            "collapse_episodes_after_99": 0,
            "horizon_min_test_acc": None,
            "horizon_collapse_count": 0,
            "rmst_99": float(search_budget),
            "rmst_95": float(search_budget),
            "final_train_acc": 0.0,
            "final_test_acc": 0.0,
        }

    steps = [int(r["step"]) for r in eval_history]
    tr_accs = [float(r["train_acc"]) for r in eval_history]
    te_accs = [float(r["test_acc"]) for r in eval_history]
    walls = [float(r["train_wall_s"]) for r in eval_history]
    e2e_walls: list[Optional[float]] = [
        float(r["end_to_end_wall_s"]) if r.get("end_to_end_wall_s") is not None else None
        for r in eval_history
    ]
    if steps[0] < 0 or any(b <= a for a, b in zip(steps, steps[1:])):
        raise ValueError("Evaluation steps must be nonnegative and strictly increasing")
    if any(not 0 <= a <= 1 for a in tr_accs + te_accs):
        raise ValueError("Accuracy must be finite and in [0, 1]")
    if any(not math.isfinite(w) or w < 0 for w in walls) or any(b < a for a, b in zip(walls, walls[1:])):
        raise ValueError("Training time must be finite, nonnegative and nondecreasing")
    max_step = steps[-1]

    t_train_99 = next((s for s, a in zip(steps, tr_accs) if a >= 0.99), None)
    # New runs have an independent training monitor. Historical runs must use
    # only the observed joint evaluations, with no interpolation between them.
    if first_train_99_step is not None:
        # An earlier off-grid crossing is possible. An on-grid crossing must
        # agree with the recorded full-split accuracy at that very update.
        if (
            not 0 <= first_train_99_step <= max_step
            or (t_train_99 is not None and first_train_99_step > t_train_99)
            or (first_train_99_step in steps and first_train_99_step != t_train_99)
        ):
            raise ValueError("Training monitor crossing conflicts with the evaluation history")
        t_train_99 = first_train_99_step
    t_first_95 = next((s for s, a in zip(steps, te_accs) if a >= 0.95 and s <= search_budget), None)
    t_first_99 = next((s for s, a in zip(steps, te_accs) if a >= 0.99 and s <= search_budget), None)
    w_first_99 = next((w for s, a, w in zip(steps, te_accs, walls) if a >= 0.99 and s <= search_budget), None)

    def _find_sustained(
        thresh: float,
    ) -> tuple[Optional[int], Optional[float], Optional[int], Optional[float], Optional[float], Optional[float]]:
        for idx, (s, a, w, e2e) in enumerate(zip(steps, te_accs, walls, e2e_walls)):
            if s > search_budget:
                break
            if a < thresh:
                continue
            req_end = s + stability_horizon
            if max_step < req_end:
                # Run did not execute the full mandatory post-crossing horizon.
                continue
            ok = True
            ver_step: Optional[int] = None
            ver_wall: Optional[float] = None
            ver_e2e: Optional[float] = None
            for j in range(idx, len(steps)):
                if steps[j] >= req_end and ver_step is None:
                    # First evaluation at or after the verification deadline.
                    if steps[j] == req_end and te_accs[j] < thresh:
                        ok = False
                        break
                    ver_step = steps[j]
                    ver_wall = walls[j]
                    ver_e2e = e2e_walls[j]
                    break
                if te_accs[j] < thresh:
                    ok = False
                    break
            if ok and ver_step is not None:
                return s, w, ver_step, ver_wall, e2e, ver_e2e
        return None, None, None, None, None, None

    t_sust_95, w_sust_95, t_ver_95, w_ver_95, _, _ = _find_sustained(0.95)
    t_sust_99, w_sust_99, t_ver_99, w_ver_99, e2e_sust_99, e2e_ver_99 = _find_sustained(0.99)

    # Track both full-run and matched-horizon [t_first_99, t_first_99 + H_min] collapse stats (Review #2 M6),
    # plus discrete collapse episodes (contiguous <95% intervals separated by >=95% recovery, Review #4 M6).
    post_min = None
    collapse_count = 0
    collapse_episodes = 0
    horizon_min = None
    horizon_collapse_count = 0
    if t_first_99 is not None:
        after = [a for s, a in zip(steps, te_accs) if s >= t_first_99]
        in_horizon = [a for s, a in zip(steps, te_accs) if t_first_99 <= s <= t_first_99 + stability_horizon]
        if after:
            post_min = float(min(after))
            collapse_count = int(sum(1 for a in after if a < 0.95))
            in_ep = False
            for a in after:
                if a < 0.95 and not in_ep:
                    collapse_episodes += 1
                    in_ep = True
                elif a >= 0.95:
                    in_ep = False
        if in_horizon:
            horizon_min = float(min(in_horizon))
            horizon_collapse_count = int(sum(1 for a in in_horizon if a < 0.95))

    dnf_tr = t_train_99 is None
    dnf_te = (not dnf_tr) and (t_sust_99 is None)
    delay_99 = (t_sust_99 - t_train_99) if (t_sust_99 is not None and t_train_99 is not None) else None
    if dnf_tr:
        outcome_category = "never_memorized"
    elif t_sust_99 is not None:
        outcome_category = "qualified_after_collapse" if collapse_count > 0 else "qualified_no_collapse"
    elif t_first_99 is None:
        outcome_category = "memorized_never_crossed"
    elif collapse_count > 0:
        outcome_category = "crossed_collapsed_dnf"
    else:
        outcome_category = "crossed_unstable_dnf"

    return {
        "t_train_99": t_train_99,
        "t_first_95": t_first_95,
        "t_first_99": t_first_99,
        "t_sustained_95": t_sust_95,
        "t_sustained_99": t_sust_99,
        "t_verified_95": t_ver_95,
        "t_verified_99": t_ver_99,
        "w_sustained_95": w_sust_95,
        "w_sustained_99": w_sust_99,
        "w_verified_95": w_ver_95,
        "w_verified_99": w_ver_99,
        "end_to_end_w_sustained_99": e2e_sust_99,
        "end_to_end_w_verified_99": e2e_ver_99,
        "w_first_99": w_first_99,
        "delay_99": delay_99,
        "post_cross_min_test_acc": post_min,
        "collapse_count_after_99": collapse_count,
        "collapse_episodes_after_99": collapse_episodes,
        "horizon_min_test_acc": horizon_min,
        "horizon_collapse_count": horizon_collapse_count,
        "collapsed": collapse_count > 0,
        "dnf_tr": dnf_tr,
        "dnf_te": dnf_te,
        "outcome_category": outcome_category,
        "rmst_99": float(t_sust_99 if t_sust_99 is not None else search_budget),
        "rmst_95": float(t_sust_95 if t_sust_95 is not None else search_budget),
        "final_train_acc": tr_accs[-1],
        "final_test_acc": te_accs[-1],
    }


def _gini_coefficient(values: np.ndarray) -> float:
    """Compute Hurley-Rickard Gini sparsity index in [0, 1] on non-negative array."""
    v = np.sort(np.abs(values.astype(np.float64)).ravel())
    n = v.size
    total = float(v.sum())
    if n == 0 or total <= 1e-30:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * v)) / (n * total) - (n + 1.0) / n)


def _ipr_and_neff(power: np.ndarray) -> tuple[float, float]:
    """Return disambiguated (IPR_conc = sum q_i^2, N_eff = 1 / sum q_i^2)."""
    p = np.maximum(power.astype(np.float64).ravel(), 0.0)
    total = float(p.sum())
    if total <= 1e-30:
        return 0.0, 0.0
    q = p / total
    ipr_conc = float(np.sum(q * q))
    n_eff = float(1.0 / ipr_conc) if ipr_conc > 1e-30 else 0.0
    return ipr_conc, n_eff


@torch.no_grad()
def compute_fourier_diagnostics(
    model: nn.Module,
    dataset: DatasetBundle,
    prefix_ks: tuple[int, ...] = (5, 10, 20),
    loss_cfg: Optional[LossConfig] = None,
) -> dict[str, Any]:
    """Compute 2D Fourier progress measures on modular addition, subtraction and a control.

    Local explanation:
        Evaluates model logits on the full `p x p` grid, takes the 2D FFT over `(a, b)`,
        measures task-aligned non-constant diagonal `(k, k)` (or `(k, -k)` for sub) power
        share over total non-DC power, computes adaptive `K_95` (minimum descending-power
        conjugate-pair prefix hitting >=95% held-out accuracy), evaluates adaptations of Nanda et al. restricted
        and excluded losses at `K in {5, 10, 20}`, and computes embedding Fourier Gini,
        IPR_conc, and N_eff.
    Global context:
        Power in the aligned family is descriptive. Masked memorization can
        also contribute power. See https://arxiv.org/html/2608.07436v2.
    """
    if dataset.task_name not in ("mod_add_nanda", "mod_sub_nanda", "mod_add_power", "random_label_nanda"):
        return {"applicable": False}

    p = dataset.modulus
    if p < 3 or p % 2 == 0:
        return {"applicable": False, "reason": "Paired modes require an odd modulus >= 3"}
    model_was_training = model.training
    model.eval()

    # Evaluate full p x p grid in chunks using loss-consistent decision logits (Review #5 C3).
    chunks = []
    bs = 2048
    for i in range(0, len(dataset.all_inputs), bs):
        out = predict_logits(model, dataset.all_inputs[i : i + bs], loss_cfg=loss_cfg)
        # Include special-token logits when they are possible model predictions.
        chunks.append(out.to(torch.float64))
    logits_full = torch.cat(chunks, dim=0)
    require_finite(logits_full, "Fourier diagnostic logits")
    logits_grid = logits_full.view(p, p, -1)  # (a, b, output class)

    # 2D DFT along (a, b) axes on raw logits AND softmax-invariant class-centered logits (Review #4 C3).
    fft2 = torch.fft.fft2(logits_grid, dim=(0, 1))
    power2d = (fft2.real.square() + fft2.imag.square()).sum(dim=-1)  # (p, p)
    # Omit DC before reduction. Subtracting it afterward can lose all the
    # nonconstant power. https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html
    total_non_dc = float(power2d.reshape(-1)[1:].sum().item())

    logits_mean = logits_grid.mean(dim=-1, keepdim=True)
    logits_centered = logits_grid - logits_mean
    fft2_c = torch.fft.fft2(logits_centered, dim=(0, 1))
    power2d_c = (fft2_c.real.square() + fft2_c.imag.square()).sum(dim=-1)
    total_non_dc_c = float(power2d_c.reshape(-1)[1:].sum().item())
    common_mode_power_share = float(max(total_non_dc - total_non_dc_c, 0.0) / max(total_non_dc, 1e-30))

    # Task-aligned frequency family: (k, k) for addition, (k, p - k) for subtraction.
    is_sub = dataset.task_name == "mod_sub_nanda"
    half = (p - 1) // 2
    pair_powers = np.zeros(half, dtype=np.float64)
    family_power = 0.0
    centered_family_power = 0.0
    for k in range(1, half + 1):
        b1 = (p - k) if is_sub else k
        b2 = k if is_sub else (p - k)
        p_pair = float(power2d[k, b1].item() + power2d[p - k, b2].item())
        pair_powers[k - 1] = p_pair
        family_power += p_pair
        centered_family_power += float(power2d_c[k, b1].item() + power2d_c[p - k, b2].item())

    family_power_share = family_power / max(total_non_dc, 1e-30)
    centered_family_power_share = centered_family_power / max(total_non_dc_c, 1e-30)
    fam_ipr, fam_neff = _ipr_and_neff(pair_powers)
    full_non_dc = power2d.detach().cpu().numpy().copy()
    full_non_dc[0, 0] = 0.0
    _, full_neff = _ipr_and_neff(full_non_dc)

    # Rank conjugate pairs k in {1..half} by descending power in the task-aligned family.
    order = np.argsort(-pair_powers, kind="stable")  # break ties by increasing frequency
    train_mask = dataset.train_mask
    test_mask = ~train_mask
    targets_all = dataset.all_targets

    def _eval_prefix(k_count: int) -> tuple[float, float, float]:
        """Return (restricted_test_acc, restricted_test_loss, excluded_train_loss)."""
        keep = torch.zeros((p, p), dtype=torch.bool, device=fft2.device)
        keep[0, 0] = True
        excl = torch.ones((p, p), dtype=torch.bool, device=fft2.device)
        for freq_idx in order[:k_count]:
            fk = int(freq_idx) + 1
            b1 = (p - fk) if is_sub else fk
            b2 = fk if is_sub else (p - fk)
            keep[fk, b1] = True
            keep[p - fk, b2] = True
            excl[fk, b1] = False
            excl[p - fk, b2] = False
        restr_logits = torch.fft.ifft2(fft2 * keep.unsqueeze(-1), dim=(0, 1)).real.reshape(p * p, -1)
        excl_logits = torch.fft.ifft2(fft2 * excl.unsqueeze(-1), dim=(0, 1)).real.reshape(p * p, -1)
        restr_test_acc = float((restr_logits[test_mask].argmax(dim=-1) == targets_all[test_mask]).double().mean().item())
        restr_test_loss = float(float64_cross_entropy(restr_logits[test_mask], targets_all[test_mask]).item())
        excl_train_loss = float(float64_cross_entropy(excl_logits[train_mask], targets_all[train_mask]).item())
        return restr_test_acc, restr_test_loss, excl_train_loss

    prefix_metrics: dict[str, dict[str, float]] = {}
    for k_pref in prefix_ks:
        k_use = min(k_pref, half)
        r_acc, r_loss, e_loss = _eval_prefix(k_use)
        prefix_metrics[f"k{k_use}"] = {
            "restricted_test_acc": r_acc,
            "restricted_test_loss": r_loss,
            "excluded_train_loss": e_loss,
        }

    # Prefix accuracy can fall when an opposing mode is added. Test every prefix
    # in order. With only (k, ±k) modes the inverse FFT is a function of a±b,
    # so we need p representative score vectors per prefix, not p² full grids.
    # https://docs.pytorch.org/docs/stable/generated/torch.fft.fft2.html
    k_95: Optional[int] = None
    ks = torch.as_tensor(order + 1, device=fft2.device)
    coeff = fft2[ks, -ks if is_sub else ks]
    vals = torch.arange(p, device=fft2.device)
    angle = ((ks[:, None] * vals) % p).double() * (2 * math.pi / p)
    phase = torch.polar(torch.ones_like(angle), angle)
    # DC plus each complex coefficient and its conjugate. The common positive
    # inverse FFT divisor p² cancels in the argmax.
    scores = fft2[0, 0].real + (2 * (phase[..., None] * coeff[:, None, :]).real).cumsum(0)
    orbit = (vals[:, None] + (-vals if is_sub else vals)).remainder(p).reshape(-1)[test_mask]
    predicted = scores.argmax(dim=-1)[:, orbit]
    hits = (predicted == targets_all[test_mask]).sum(dim=-1)
    qualifying = torch.where(100 * hits >= 95 * predicted.size(1))[0]
    if qualifying.numel():
        k_95 = int(qualifying[0].item()) + 1

    # Embedding 1D DFT spectrum over the p numeric token rows.
    emb_weight = (
        model.token_embed.weight[:p] if hasattr(model, "token_embed") else model.token_embeddings.weight[:p]
    ).detach().to(torch.float64)
    emb_fft = torch.fft.rfft(emb_weight, dim=0)  # (half+1, d_model)
    emb_freq_norms = torch.linalg.vector_norm(emb_fft[1:], dim=-1).cpu().numpy()  # exclude DC
    emb_freq_power = emb_freq_norms ** 2
    emb_ipr, emb_neff = _ipr_and_neff(emb_freq_power)
    emb_gini = _gini_coefficient(emb_freq_norms)
    top5_emb_energy = float(np.sort(emb_freq_power)[-min(5, len(emb_freq_power)):].sum() / max(emb_freq_power.sum(), 1e-30))

    if model_was_training:
        model.train()

    return {
        "applicable": True,
        "output_classes": logits_full.size(-1),
        "prefix_search": "all_ordered_conjugate_pairs",
        "family_power_share": float(family_power_share),
        "centered_family_power_share": float(centered_family_power_share),
        "common_mode_power_share": float(common_mode_power_share),
        "family_ipr_conc": float(fam_ipr),
        "family_n_eff": float(fam_neff),
        "full_2d_n_eff": float(full_neff),
        "k_95": k_95,
        "prefixes": prefix_metrics,
        "embed_gini": float(emb_gini),
        "embed_ipr_conc": float(emb_ipr),
        "embed_n_eff": float(emb_neff),
        "embed_top5_energy": float(top5_emb_energy),
        "embed_spectrum": [float(x) for x in emb_freq_norms.tolist()],
        "top_frequencies": [int(x) + 1 for x in order[: min(20, half)].tolist()],
    }


@torch.no_grad()
def compute_causal_fourier_interventions(
    model: nn.Module,
    dataset: DatasetBundle,
    fixed_freqs: list[int],
    *,
    loss_cfg: Optional[LossConfig] = None,
    n_random_controls: int = 20,
    rng_seed: int = 20270101,
) -> dict[str, Any]:
    """Fixed-frequency causal Fourier intervention on held-out pairs vs random-mode removals.

    Local explanation:
        Given a fixed list of conjugate frequencies `fixed_freqs` (identified from the final
        converged model, per Nanda et al. 2023 §5.1 rather than re-ranked per checkpoint),
        evaluates held-out accuracy and float64 loss when:
          (1) restricting logits strictly to DC + `fixed_freqs` (`restricted`),
          (2) ablating ONLY `fixed_freqs` (`excluded`), and
          (3) ablating `len(fixed_freqs)` randomly chosen non-overlapping conjugate modes
              from the remaining `(k, ±k)` family (`random_excluded_mean/std`, averaged over
              `n_random_controls` draws) so causal specificity is separated from generic damage.
    Global context:
        Directly addresses H4 feedback in `reports/reviews/2027-01-01-independent.md` and
        `2027-01-01-methods.md` (Harmonic n=1 high diagonal power vs 25.1% accuracy).
    """
    if dataset.task_name not in ("mod_add_nanda", "mod_sub_nanda", "mod_add_power", "random_label_nanda"):
        return {"applicable": False}
    p = dataset.modulus
    if p < 3 or p % 2 == 0:
        return {"applicable": False}
    half = (p - 1) // 2
    valid_freqs = sorted({int(f) for f in fixed_freqs if 1 <= int(f) <= half})
    if not valid_freqs:
        return {"applicable": False, "reason": "No valid frequencies supplied"}

    was_training = model.training
    model.eval()
    try:
        chunks = []
        for i in range(0, len(dataset.all_inputs), 2048):
            out = predict_logits(model, dataset.all_inputs[i : i + 2048], loss_cfg=loss_cfg)
            chunks.append(out.to(torch.float64))
        logits_full = torch.cat(chunks, dim=0)
        require_finite(logits_full, "causal Fourier intervention logits")
        logits_grid = logits_full.view(p, p, -1)
        fft2 = torch.fft.fft2(logits_grid, dim=(0, 1))

        is_sub = dataset.task_name == "mod_sub_nanda"
        test_mask = ~dataset.train_mask
        targets_test = dataset.all_targets[test_mask]
        no_rev_mask = dataset.test_no_rev_mask

        def _eval_mask(freq_mask: torch.Tensor) -> dict[str, float]:
            recon = torch.fft.ifft2(fft2 * freq_mask.unsqueeze(-1), dim=(0, 1)).real.reshape(p * p, -1)
            test_logits = recon[test_mask]
            preds = test_logits.argmax(dim=-1)
            correct = preds == targets_test
            res = {
                "test_acc": float(correct.double().mean().item()),
                "test_loss_fp64": float(float64_cross_entropy(test_logits, targets_test).item()),
            }
            if no_rev_mask is not None and int(no_rev_mask.sum().item()) > 0:
                res["test_acc_no_rev"] = float(correct[no_rev_mask].double().mean().item())
            return res

        def _set_pairs(mask: torch.Tensor, freqs: list[int], val: bool) -> None:
            for fk in freqs:
                b1 = (p - fk) if is_sub else fk
                b2 = fk if is_sub else (p - fk)
                mask[fk, b1] = val
                mask[p - fk, b2] = val

        full_mask = torch.ones((p, p), dtype=torch.bool, device=fft2.device)
        baseline_eval = _eval_mask(full_mask)

        keep_mask = torch.zeros((p, p), dtype=torch.bool, device=fft2.device)
        keep_mask[0, 0] = True
        _set_pairs(keep_mask, valid_freqs, True)
        restricted_eval = _eval_mask(keep_mask)

        excl_mask = torch.ones((p, p), dtype=torch.bool, device=fft2.device)
        _set_pairs(excl_mask, valid_freqs, False)
        excluded_eval = _eval_mask(excl_mask)

        # Matched random-mode ablation control using non-target conjugate pairs.
        other_freqs = [f for f in range(1, half + 1) if f not in set(valid_freqs)]
        rng = np.random.default_rng(rng_seed)
        k_ctrl = min(len(valid_freqs), len(other_freqs))
        rand_accs: list[float] = []
        rand_losses: list[float] = []
        if k_ctrl > 0:
            for _ in range(n_random_controls):
                chosen = rng.choice(other_freqs, size=k_ctrl, replace=False).tolist()
                rmask = torch.ones((p, p), dtype=torch.bool, device=fft2.device)
                _set_pairs(rmask, [int(x) for x in chosen], False)
                r_eval = _eval_mask(rmask)
                rand_accs.append(r_eval["test_acc"])
                rand_losses.append(r_eval["test_loss_fp64"])

        return {
            "applicable": True,
            "fixed_freqs": valid_freqs,
            "k": len(valid_freqs),
            "baseline": baseline_eval,
            "restricted": restricted_eval,
            "excluded": excluded_eval,
            "random_excluded_test_acc_mean": float(np.mean(rand_accs)) if rand_accs else None,
            "random_excluded_test_acc_std": float(np.std(rand_accs)) if rand_accs else None,
            "random_excluded_test_loss_mean": float(np.mean(rand_losses)) if rand_losses else None,
            "causal_specificity_acc_gap": (
                float(np.mean(rand_accs) - excluded_eval["test_acc"]) if rand_accs else None
            ),
        }
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def compute_geometry_diagnostics(model: nn.Module, *, include_gradient: bool = True) -> dict[str, float | None]:
    """Only request cos(G,W) before the optimizer changes the weights or gradients."""
    sq_sum = 0.0
    n_params = 0
    max_spec = 0.0
    eff_ranks: list[float] = []
    dot_gw = 0.0
    g_sq = 0.0
    w_sq_for_grad = 0.0

    for p in model.parameters():
        w = p.detach().to(torch.float32)
        require_finite(w, "weights in geometry diagnostic")
        w_sq = float(w.square().sum().item())
        sq_sum += w_sq
        n_params += p.numel()
        if w.ndim == 2 and min(w.shape) >= 2:
            s = torch.linalg.svdvals(w)
            max_spec = max(max_spec, float(s[0].item()))
            s_prob = s / s.sum().clamp(min=1e-12)
            ent = -float((s_prob * s_prob.clamp(min=1e-12).log()).sum().item())
            eff_ranks.append(math.exp(ent))
        if include_gradient and p.grad is not None:
            g = p.grad.detach().to(torch.float32)
            dot_gw += float((g * w).sum().item())
            g_sq += float(g.square().sum().item())
            w_sq_for_grad += w_sq

    rms_norm = math.sqrt(sq_sum / max(n_params, 1))
    # Zero gradient or weight norm leaves the angle undefined.
    nlm_cos = dot_gw / (math.sqrt(g_sq) * math.sqrt(w_sq_for_grad)) if g_sq > 0 and w_sq_for_grad > 0 else None
    return {
        "rms_weight_norm": float(rms_norm),
        "frobenius_norm": float(math.sqrt(sq_sum)),
        "max_spectral_norm": float(max_spec),
        "mean_effective_rank": float(np.mean(eff_ranks)) if eff_ranks else 0.0,
        "nlm_grad_weight_cos": nlm_cos,
        "abs_nlm_grad_weight_cos": abs(nlm_cos) if nlm_cos is not None else None,
    }


def compute_ce_zero_sum_error(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_cfg: Optional[LossConfig] = None,
) -> dict[str, float]:
    """Compare stock, cancellation-resistant, and actual training-loss logit gradients.

    Local explanation:
        Computes `|1^T g|` for stock float32 CE, float32 `log1p`-CE, and the configured
        training objective (e.g., `stablemax`, `fp64_ce`, `stock_ce`, `log1p_ce`, `harmonic`
        on Euclidean log-scores, or `r2g` logit term) alongside a float64 log1p reference.
    """
    z32 = logits.detach().to(torch.float32).requires_grad_(True)
    loss32 = F.cross_entropy(z32, targets)
    g32 = torch.autograd.grad(loss32, z32)[0]
    g_acc = torch.autograd.grad(accurate_cross_entropy(z32, targets), z32)[0]
    row_sum_err = float(g32.sum(dim=-1).abs().max().item()) * float(logits.shape[0])
    log1p_err = float(g_acc.sum(dim=-1).abs().max().item()) * float(logits.shape[0])
    # Compute zero-sum error for the actual configured training loss on these decision scores.
    actual_err = log1p_err
    if loss_cfg is not None:
        if loss_cfg.name == "stock_ce":
            actual_err = row_sum_err
        elif loss_cfg.name == "stablemax":
            z_sm = logits.detach().to(torch.float32).requires_grad_(True)
            g_sm = torch.autograd.grad(stablemax_cross_entropy(z_sm, targets), z_sm)[0]
            actual_err = float(g_sm.sum(dim=-1).abs().max().item()) * float(logits.shape[0])
        elif loss_cfg.name == "fp64_ce":
            z_64 = logits.detach().to(torch.float64).requires_grad_(True)
            g_64_act = torch.autograd.grad(float64_cross_entropy(z_64, targets), z_64)[0]
            actual_err = float(g_64_act.sum(dim=-1).abs().max().item()) * float(logits.shape[0])
        elif loss_cfg.name in ("log1p_ce", "harmonic", "r2g"):
            actual_err = log1p_err
        else:
            z_fb = logits.detach().to(torch.float32).requires_grad_(True)
            g_fb = torch.autograd.grad(stock_cross_entropy(z_fb, targets), z_fb)[0]
            actual_err = float(g_fb.sum(dim=-1).abs().max().item()) * float(logits.shape[0])
    # A higher-precision cancellation-resistant reference still has finite precision.
    z64 = logits.detach().to(torch.float64).requires_grad_(True)
    loss64 = float64_cross_entropy(z64, targets)
    g64 = torch.autograd.grad(loss64, z64)[0]
    rel_err = float((g32.to(torch.float64) - g64).norm().item() / g64.norm().clamp(min=1e-30).item())
    # Rounding can yield zero stock CE while the float64 reference remains positive.
    per32 = F.cross_entropy(logits.detach().to(torch.float32), targets, reduction="none")
    C_c = logits.shape[1]
    t_col = targets.unsqueeze(-1)
    idx = torch.arange(C_c - 1, device=logits.device).unsqueeze(0)
    other_idx = idx + (idx >= t_col).to(torch.long)
    z64_d = logits.detach().to(torch.float64)
    x64 = torch.logsumexp(z64_d.gather(-1, other_idx) - z64_d.gather(-1, t_col), dim=-1)
    per64 = torch.where(x64 > 0.0, x64 + torch.log1p(torch.exp(-x64.clamp(min=0.0))), torch.log1p(torch.exp(x64.clamp(max=0.0))))
    sc_frac = float(((per32 == 0.0) & (per64 > 0.0)).float().mean().item())
    return {
        "stock_ce_zero_sum_max_err": row_sum_err,
        "log1p_ce_zero_sum_max_err": log1p_err,
        "actual_loss_zero_sum_max_err": actual_err,
        "stock_ce_rel_grad_err": rel_err,
        "softmax_collapse_frac": sc_frac,
    }


def fit_float64_linear_probe(
    model: nn.Module,
    dataset: DatasetBundle,
    max_iter: int = 80,
    ridge: float = 1e-4,
) -> dict[str, float]:
    """Fit a training-only float64 linear decoder on frozen penultimate features.

    Global context:
        This local decoder uses a scalar normalization, fixed L2 penalty and
        PyTorch LBFGS. Janati et al. use SVD preconditioning, validation-based
        selection and L-BFGS-B (https://arxiv.org/html/2608.07436v2). Decodability
        alone does not localize the cause of an accuracy drop.
    """
    was_train = model.training
    model.eval()
    with torch.no_grad():
        _, aux_tr = model(dataset.train_inputs, return_aux=True)
        _, aux_te = model(dataset.test_inputs, return_aux=True)
        h_tr = aux_tr.final_hidden.detach().to(torch.float64)
        h_te = aux_te.final_hidden.detach().to(torch.float64)
        y_tr = dataset.train_targets
        y_te = dataset.test_targets

    d = h_tr.shape[-1]
    c = dataset.num_classes
    # Normalize feature scale for clean float64 L-BFGS conditioning.
    scale = h_tr.norm(dim=-1).mean().clamp(min=1e-12)
    h_tr_n = h_tr / scale
    h_te_n = h_te / scale

    w_probe = torch.zeros((c, d), dtype=torch.float64, device=h_tr.device, requires_grad=True)
    opt = torch.optim.LBFGS([w_probe], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        logits = F.linear(h_tr_n, w_probe)
        loss = F.cross_entropy(logits, y_tr) + 0.5 * ridge * w_probe.square().mean()
        loss.backward()
        return loss

    opt.step(_closure)
    with torch.no_grad():
        train_scores, test_scores = F.linear(h_tr_n, w_probe), F.linear(h_te_n, w_probe)
        require_finite(train_scores, "training probe logits")
        require_finite(test_scores, "held-out probe logits")
        tr_acc = float((train_scores.argmax(dim=-1) == y_tr).float().mean().item())
        te_acc = float((test_scores.argmax(dim=-1) == y_te).float().mean().item())
    if was_train:
        model.train()
    return {"probe_train_acc": tr_acc, "probe_test_acc": te_acc}


def estimate_step_flops(
    model_cfg: ModelConfig,
    seq_len: int,
    num_classes: int,
    batch_size: int,
    opt_cfg: OptimizerConfig,
) -> float:
    """Estimate training-step FLOPs (forward + backward + optimizer polar/K-FAC overhead).

    Local explanation:
        Counts ~6 * N_params_active * tokens for dense matmuls (2*fwd + 4*bwd) plus
        a proxy for Polar Express / NS iterations (`6 * steps * m * n * min(m, n)`)
        and amortized `1/K` Kronecker covariance + `eigh` cost for Go-MUON.
    """
    d = model_cfg.d_model
    d_mlp = model_cfg.d_mlp
    L = model_cfg.num_layers
    # Per-layer forward matmuls: QKV (3*d^2), Out (d^2), Attn scores (2*T*d), MLP (2*d*d_mlp).
    per_tok_layer = 2.0 * (4 * d * d + 2 * seq_len * d + 2 * d * d_mlp)
    fwd_flops = batch_size * (L * seq_len * per_tok_layer + 2.0 * d * num_classes)
    train_flops = 3.0 * fwd_flops  # fwd + 2x bwd

    opt_flops = 0.0
    layer_shapes = [(3 * d, d), (d, d), (d_mlp, d), (d, d_mlp)] * L
    if opt_cfg.name in ("muon", "lean5", "normuon", "muon_hyperball", "angular_muown", "c_muon", "go_muon"):
        for m, n in layer_shapes:
            s_min, s_max = min(m, n), max(m, n)
            if opt_cfg.polar_method == "svd":
                opt_flops += 14.0 * s_min * s_min * s_max
            else:
                # Each quintic NS/PolarExpress step does ~3 matmuls of size (s_min, s_min, s_max).
                opt_flops += 6.0 * opt_cfg.polar_steps * s_min * s_min * s_max
    if opt_cfg.name == "go_muon":
        k = max(opt_cfg.kfac_refresh_k, 1)
        for idx_l, (m, n) in enumerate(layer_shapes):
            # Active token count: final-layer out/MLP only process t=-1 (1 token); others T tokens.
            is_last_block = idx_l >= 4 * (L - 1)
            eff_toks = batch_size if (is_last_block and (idx_l % 4) != 0) else batch_size * seq_len
            opt_flops += (2.0 * eff_toks * (m * m + n * n) + 10.0 * (m**3 + n**3)) / k
            opt_flops += 4.0 * (m * m * n + m * n * n)
    elif opt_cfg.name == "soap":
        for m, n in layer_shapes:
            # Kronecker eigenbasis updates (amortized ~1/10) + per-step basis projections 2*(m^2 n + m n^2).
            opt_flops += 4.0 * (m * m * n + m * n * n) + 1.0 * (m**3 + n**3)
    elif opt_cfg.name == "egd_rsvd":
        r = opt_cfg.egd_rank or 36
        for m, n in layer_shapes:
            r_eff = min(r, m, n)
            opt_flops += 8.0 * m * n * r_eff + 14.0 * m * r_eff * r_eff
    elif opt_cfg.name == "egd_svd":
        for m, n in layer_shapes:
            s_min, s_max = min(m, n), max(m, n)
            opt_flops += 14.0 * s_min * s_min * s_max
    return float(train_flops + opt_flops)
