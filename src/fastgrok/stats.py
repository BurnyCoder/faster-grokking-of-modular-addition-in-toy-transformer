"""Paired confirmatory statistical inference and provenance verification for Campaign v2.

Global context:
    Implements the locked statistical analysis plan in `reports/preregistration-v2.md` §5,
    directly addressing the statistical review in `reports/reviews/2027-01-01-independent.md`:
      - Cryptographic paired verification of `init_weight_sha256` and `split_indices_sha256`
        within every paired seed across Track 1A arms.
      - Exact two-sided paired Wilcoxon signed-rank test (`scipy.stats.wilcoxon`) with
        Holm-Bonferroni adjustment across the locked primary family (`M = 6`).
      - Marginal median ratio `R = med_cand / med_base` with 10,000-resample paired
        percentile bootstrap 95% CI (plus BCa when jackknife variance is strictly positive),
        reporting `"censored"` explicitly if either arm's median is censored (>=50% DNF).
      - Paired Hodges-Lehmann pseudomedian difference + 95% bootstrap CI and exact sign test.
      - Common-horizon Restricted Mean Survival Time (RMST) in both steps and seconds.
      - Exact two-sided McNemar test on discordant paired binary outcomes over the complete
        common risk set (both `retained_success` and `post_cross_collapse`), alongside
        full 7-category multinomial outcome counts, conditional collapse rate, and
        historical Fisher's exact comparator.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from scipy import stats


OUTCOME_CATEGORIES: tuple[str, ...] = (
    "qualified_no_collapse",
    "qualified_after_collapse",
    "crossed_collapsed_dnf",
    "crossed_unstable_dnf",
    "memorized_never_crossed",
    "never_memorized",
    "numerical_failure",
)


def _seed_of(record: dict[str, Any]) -> int:
    return int(record["config"]["train"]["seed"])


def _is_failure(record: dict[str, Any]) -> bool:
    return record.get("status") == "numerical_failure"


def _outcome_category(record: dict[str, Any]) -> str:
    if _is_failure(record):
        return "numerical_failure"
    stab = record["stability"]
    if "outcome_category" in stab and stab["outcome_category"] in OUTCOME_CATEGORIES:
        return str(stab["outcome_category"])
    if stab.get("dnf_tr"):
        return "never_memorized"
    if stab.get("t_sustained_99") is not None:
        return "qualified_after_collapse" if stab.get("collapsed") else "qualified_no_collapse"
    if stab.get("t_first_99") is None:
        return "memorized_never_crossed"
    if stab.get("collapsed"):
        return "crossed_collapsed_dnf"
    return "crossed_unstable_dnf"


def align_paired_runs(
    arm_a: list[dict[str, Any]],
    arm_b: list[dict[str, Any]],
) -> list[tuple[int, dict[str, Any], dict[str, Any]]]:
    """Align two run lists strictly by training seed and reject missing or duplicate seeds."""
    map_a: dict[int, dict[str, Any]] = {}
    map_b: dict[int, dict[str, Any]] = {}
    for rec in arm_a:
        s = _seed_of(rec)
        if s in map_a:
            raise ValueError(f"Duplicate seed {s} in arm A")
        map_a[s] = rec
    for rec in arm_b:
        s = _seed_of(rec)
        if s in map_b:
            raise ValueError(f"Duplicate seed {s} in arm B")
        map_b[s] = rec
    if set(map_a.keys()) != set(map_b.keys()):
        raise ValueError(
            f"Unmatched paired seeds: only_in_A={sorted(set(map_a) - set(map_b))}, "
            f"only_in_B={sorted(set(map_b) - set(map_a))}"
        )
    if not map_a:
        raise ValueError("Paired contrast requires at least one matched seed")
    return [(s, map_a[s], map_b[s]) for s in sorted(map_a.keys())]


def verify_paired_provenance(
    arm_a: list[dict[str, Any]],
    arm_b: list[dict[str, Any]],
    *,
    require_init_hash: bool = True,
    require_split_hash: bool = True,
) -> list[tuple[int, dict[str, Any], dict[str, Any]]]:
    """Verify exact seed alignment and identical initial weights / splits across paired arms."""
    pairs = align_paired_runs(arm_a, arm_b)
    for seed, ra, rb in pairs:
        pa = ra.get("provenance", {})
        pb = rb.get("provenance", {})
        if require_split_hash:
            sa, sb = pa.get("split_indices_sha256"), pb.get("split_indices_sha256")
            if not sa or not sb or sa != sb:
                raise ValueError(f"Seed {seed}: split_indices_sha256 mismatch ({sa!r} vs {sb!r})")
        if require_init_hash:
            wa, wb = pa.get("init_weight_sha256"), pb.get("init_weight_sha256")
            if not wa or not wb or wa != wb:
                raise ValueError(f"Seed {seed}: init_weight_sha256 mismatch ({wa!r} vs {wb!r})")
    return pairs


def _hodges_lehmann(diffs: np.ndarray) -> float:
    """Compute the paired Hodges-Lehmann pseudomedian of paired differences."""
    n = len(diffs)
    walsh = [(diffs[i] + diffs[j]) * 0.5 for i in range(n) for j in range(i, n)]
    return float(np.median(walsh))


def _paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    stat_fn,
    *,
    n_boot: int = 10_000,
    seed: int = 20270101,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired percentile 95% CI and non-degenerate BCa 95% CI when well-defined."""
    n = len(a)
    point = stat_fn(a, b)
    if point is None or not math.isfinite(point):
        return {"point": None, "ci_low": None, "ci_high": None, "bca_low": None, "bca_high": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = []
    for row in idx:
        v = stat_fn(a[row], b[row])
        if v is not None and math.isfinite(v):
            vals.append(float(v))
    if len(vals) < max(100, n_boot // 10):
        return {"point": float(point), "ci_low": None, "ci_high": None, "bca_low": None, "bca_high": None}
    arr = np.asarray(vals, dtype=np.float64)
    lo = float(np.quantile(arr, alpha / 2.0))
    hi = float(np.quantile(arr, 1.0 - alpha / 2.0))

    # Optional BCa interval (only emitted when jackknife variance and bias-correction are finite).
    bca_lo: Optional[float] = None
    bca_hi: Optional[float] = None
    if n >= 4:
        prop_less = float(np.mean(arr < point))
        if 0.0 < prop_less < 1.0:
            z0 = float(stats.norm.ppf(prop_less))
            jack = []
            for i in range(n):
                mask = np.ones(n, dtype=bool)
                mask[i] = False
                jv = stat_fn(a[mask], b[mask])
                if jv is not None and math.isfinite(jv):
                    jack.append(float(jv))
            if len(jack) == n:
                j_arr = np.asarray(jack, dtype=np.float64)
                j_diff = np.mean(j_arr) - j_arr
                denom = 6.0 * (float(np.sum(j_diff ** 2)) ** 1.5)
                if denom > 1e-18:
                    acc = float(np.sum(j_diff ** 3)) / denom
                    za_lo = float(stats.norm.ppf(alpha / 2.0))
                    za_hi = float(stats.norm.ppf(1.0 - alpha / 2.0))
                    p_lo = float(stats.norm.cdf(z0 + (z0 + za_lo) / max(1.0 - acc * (z0 + za_lo), 1e-9)))
                    p_hi = float(stats.norm.cdf(z0 + (z0 + za_hi) / max(1.0 - acc * (z0 + za_hi), 1e-9)))
                    if 0.0 < p_lo < p_hi < 1.0:
                        bca_lo = float(np.quantile(arr, p_lo))
                        bca_hi = float(np.quantile(arr, p_hi))
    return {"point": float(point), "ci_low": lo, "ci_high": hi, "bca_low": bca_lo, "bca_high": bca_hi}


def _arm_summary(runs: list[dict[str, Any]], search_budget: int, wall_horizon_s: Optional[float]) -> dict[str, Any]:
    """Summarize step, dual-clock, collapse, DNF, and multinomial counts for one arm."""
    n = len(runs)
    counts = {cat: 0 for cat in OUTCOME_CATEGORIES}
    t_steps = []
    w_onset = []
    w_ver = []
    e2e_ver = []
    rmst_steps = []
    rmst_wall = []
    crossed_n = 0
    collapsed_n = 0
    retained_n = 0
    dnf_or_fail_n = 0

    for rec in runs:
        cat = _outcome_category(rec)
        counts[cat] += 1
        if _is_failure(rec):
            t_steps.append(float(search_budget + 1))
            rmst_steps.append(float(search_budget))
            if wall_horizon_s is not None:
                rmst_wall.append(float(wall_horizon_s))
            dnf_or_fail_n += 1
            continue
        stab = rec["stability"]
        ts = stab.get("t_sustained_99")
        tf = stab.get("t_first_99")
        col = bool(stab.get("collapsed", False))
        if tf is not None:
            crossed_n += 1
        if tf is not None and col:
            collapsed_n += 1
        if ts is not None and not col:
            retained_n += 1
        if ts is None:
            dnf_or_fail_n += 1
            t_steps.append(float(search_budget + 1))
            rmst_steps.append(float(search_budget))
            if wall_horizon_s is not None:
                rmst_wall.append(float(wall_horizon_s))
        else:
            t_steps.append(float(ts))
            rmst_steps.append(float(min(ts, search_budget)))
            wo = stab.get("w_sustained_99")
            wv = stab.get("w_verified_99")
            ev = stab.get("end_to_end_w_verified_99")
            if wo is not None:
                w_onset.append(float(wo))
                if wall_horizon_s is not None:
                    rmst_wall.append(float(min(float(wo), wall_horizon_s)))
            elif wall_horizon_s is not None:
                rmst_wall.append(float(wall_horizon_s))
            if wv is not None:
                w_ver.append(float(wv))
            if ev is not None:
                e2e_ver.append(float(ev))

    t_arr = np.asarray(t_steps, dtype=np.float64)
    med_raw = float(np.median(t_arr))
    median_censored = med_raw > search_budget
    return {
        "n": n,
        "median_steps": None if median_censored else med_raw,
        "median_censored": median_censored,
        "rmst_steps": float(np.mean(rmst_steps)),
        "rmst_wall_s": float(np.mean(rmst_wall)) if rmst_wall else None,
        "median_w_onset_s": float(np.median(w_onset)) if len(w_onset) == n else None,
        "median_w_verified_s": float(np.median(w_ver)) if len(w_ver) == n else None,
        "median_e2e_verified_s": float(np.median(e2e_ver)) if len(e2e_ver) == n else None,
        "crossed_count": crossed_n,
        "collapsed_count": collapsed_n,
        "collapse_rate": collapsed_n / n,
        "conditional_collapse_rate": (collapsed_n / crossed_n) if crossed_n > 0 else None,
        "retained_success_count": retained_n,
        "retained_success_rate": retained_n / n,
        "dnf_or_failure_count": dnf_or_fail_n,
        "dnf_or_failure_rate": dnf_or_fail_n / n,
        "outcome_counts": counts,
    }


def paired_speed_contrast(
    cand_runs: list[dict[str, Any]],
    base_runs: list[dict[str, Any]],
    search_budget: int,
    *,
    label: str = "",
    require_provenance_hashes: bool = True,
    wall_horizon_s: Optional[float] = None,
    n_boot: int = 10_000,
    boot_seed: int = 20270101,
) -> dict[str, Any]:
    """Compute paired Wilcoxon, median-ratio CI, Hodges-Lehmann CI, sign test, and RMST."""
    pairs = verify_paired_provenance(
        cand_runs,
        base_runs,
        require_init_hash=require_provenance_hashes,
        require_split_hash=require_provenance_hashes,
    )
    n = len(pairs)
    seeds = [s for s, _, _ in pairs]
    c_runs = [rc for _, rc, _ in pairs]
    b_runs = [rb for _, _, rb in pairs]

    def _rank_step(rec: dict[str, Any]) -> float:
        if _is_failure(rec):
            return float(search_budget + 1)
        ts = rec["stability"].get("t_sustained_99")
        return float(ts) if ts is not None else float(search_budget + 1)

    def _rmst_step(rec: dict[str, Any]) -> float:
        if _is_failure(rec):
            return float(search_budget)
        ts = rec["stability"].get("t_sustained_99")
        return float(min(ts, search_budget)) if ts is not None else float(search_budget)

    # Common wall-clock horizon for RMST in seconds (avoids step-penalty unit mismatch).
    if wall_horizon_s is None:
        all_totals = [
            float(r.get("total_train_wall_s", 0.0))
            for r in (c_runs + b_runs)
            if not _is_failure(r) and r.get("total_train_wall_s") is not None
        ]
        wall_horizon_s = max(all_totals) if all_totals else None

    c_steps = np.asarray([_rank_step(r) for r in c_runs], dtype=np.float64)
    b_steps = np.asarray([_rank_step(r) for r in b_runs], dtype=np.float64)
    diffs = c_steps - b_steps  # Negative favors candidate (fewer steps).

    wins = int(np.sum(diffs < 0))
    losses = int(np.sum(diffs > 0))
    ties = int(np.sum(diffs == 0))
    non_ties = wins + losses
    if non_ties == 0:
        wilcoxon_stat = 0.0
        wilcoxon_p = 1.0
        sign_p = 1.0
    else:
        w_res = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", method="exact")
        wilcoxon_stat = float(w_res.statistic)
        wilcoxon_p = float(w_res.pvalue)
        sign_p = float(stats.binomtest(wins, non_ties, 0.5, alternative="two-sided").pvalue)

    def _median_ratio(ca: np.ndarray, ba: np.ndarray) -> Optional[float]:
        mc = float(np.median(ca))
        mb = float(np.median(ba))
        if mc > search_budget or mb > search_budget or mb <= 0.0:
            return None
        return mc / mb

    ratio_ci = _paired_bootstrap_ci(c_steps, b_steps, _median_ratio, n_boot=n_boot, seed=boot_seed)
    hl_ci = _paired_bootstrap_ci(
        c_steps, b_steps, lambda ca, ba: _hodges_lehmann(ca - ba), n_boot=n_boot, seed=boot_seed + 1
    )

    c_rmst = np.asarray([_rmst_step(r) for r in c_runs], dtype=np.float64)
    b_rmst = np.asarray([_rmst_step(r) for r in b_runs], dtype=np.float64)
    rmst_diff_ci = _paired_bootstrap_ci(
        c_rmst, b_rmst, lambda ca, ba: float(np.mean(ca - ba)), n_boot=n_boot, seed=boot_seed + 2
    )

    cand_sum = _arm_summary(c_runs, search_budget, wall_horizon_s)
    base_sum = _arm_summary(b_runs, search_budget, wall_horizon_s)

    return {
        "label": label,
        "n_pairs": n,
        "seeds": seeds,
        "search_budget": search_budget,
        "wall_horizon_s": wall_horizon_s,
        "wins_cand": wins,
        "losses_cand": losses,
        "ties": ties,
        "wilcoxon_stat": wilcoxon_stat,
        "wilcoxon_p": wilcoxon_p,
        "sign_p": sign_p,
        "median_ratio": ratio_ci,
        "median_reduction_pct": (
            100.0 * (1.0 - ratio_ci["point"]) if ratio_ci["point"] is not None else None
        ),
        "meets_20pct_point": (ratio_ci["point"] is not None and ratio_ci["point"] <= 0.80),
        "meets_20pct_upper_ci": (ratio_ci["ci_high"] is not None and ratio_ci["ci_high"] < 0.80),
        "hodges_lehmann_diff": hl_ci,
        "rmst_steps_diff": rmst_diff_ci,
        "cand_summary": cand_sum,
        "base_summary": base_sum,
        "paired_steps": [
            {"seed": s, "cand": float(cs), "base": float(bs), "diff": float(cs - bs)}
            for s, cs, bs in zip(seeds, c_steps, b_steps)
        ],
    }


def apply_holm_bonferroni(contrasts: list[dict[str, Any]], *, p_key: str = "wilcoxon_p") -> list[dict[str, Any]]:
    """Apply step-down Holm-Bonferroni correction across a locked contrast family."""
    m = len(contrasts)
    indexed = sorted(enumerate(contrasts), key=lambda kv: float(kv[1][p_key]))
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, item) in enumerate(indexed):
        val = min(1.0, float(item[p_key]) * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    out = []
    for item, p_h in zip(contrasts, adj):
        copy = dict(item)
        copy["holm_p"] = p_h
        copy["holm_family_size"] = m
        out.append(copy)
    return out


def _exact_mcnemar(bin_a: list[bool], bin_b: list[bool]) -> dict[str, Any]:
    """Compute paired 2x2 counts and exact two-sided McNemar test on discordant pairs."""
    n11 = sum(a and b for a, b in zip(bin_a, bin_b))
    n10 = sum(a and (not b) for a, b in zip(bin_a, bin_b))  # A true, B false
    n01 = sum((not a) and b for a, b in zip(bin_a, bin_b))  # A false, B true
    n00 = sum((not a) and (not b) for a, b in zip(bin_a, bin_b))
    disc = n10 + n01
    p_mcnemar = 1.0 if disc == 0 else float(stats.binomtest(min(n10, n01), disc, 0.5, alternative="two-sided").pvalue)
    # Historical independent-group Fisher's exact comparator (retained for auditability).
    a_true, b_true = n11 + n10, n11 + n01
    a_false, b_false = n01 + n00, n10 + n00
    _, p_fisher = stats.fisher_exact([[a_true, a_false], [b_true, b_false]], alternative="two-sided")
    return {
        "n_pairs": len(bin_a),
        "both_true": n11,
        "a_only": n10,
        "b_only": n01,
        "both_false": n00,
        "discordant_pairs": disc,
        "a_rate": a_true / len(bin_a),
        "b_rate": b_true / len(bin_a),
        "mcnemar_exact_p": p_mcnemar,
        "fisher_exact_p_historical": float(p_fisher),
    }


def paired_collapse_contrast(
    treat_runs: list[dict[str, Any]],
    ctrl_runs: list[dict[str, Any]],
    search_budget: int,
    *,
    label: str = "",
    require_provenance_hashes: bool = True,
) -> dict[str, Any]:
    """Compare treatment vs control on paired binary retention and post-crossing collapse (H2)."""
    pairs = verify_paired_provenance(
        treat_runs,
        ctrl_runs,
        require_init_hash=require_provenance_hashes,
        require_split_hash=require_provenance_hashes,
    )
    t_runs = [rt for _, rt, _ in pairs]
    c_runs = [rc for _, _, rc in pairs]

    def _retained(rec: dict[str, Any]) -> bool:
        return (not _is_failure(rec)) and (rec["stability"].get("t_sustained_99") is not None) and (
            not bool(rec["stability"].get("collapsed", False))
        )

    def _collapsed(rec: dict[str, Any]) -> bool:
        return (not _is_failure(rec)) and (rec["stability"].get("t_first_99") is not None) and bool(
            rec["stability"].get("collapsed", False)
        )

    def _first_99_median(runs: list[dict[str, Any]]) -> Optional[float]:
        vals = [
            float(r["stability"]["t_first_99"])
            for r in runs
            if not _is_failure(r) and r["stability"].get("t_first_99") is not None
        ]
        return float(np.median(vals)) if len(vals) > len(runs) / 2.0 else None

    t_f99 = _first_99_median(t_runs)
    c_f99 = _first_99_median(c_runs)
    first_ratio = (t_f99 / c_f99) if (t_f99 is not None and c_f99 is not None and c_f99 > 0.0) else None

    return {
        "label": label,
        "n_pairs": len(pairs),
        "retained_success": _exact_mcnemar([_retained(r) for r in t_runs], [_retained(r) for r in c_runs]),
        "post_cross_collapse": _exact_mcnemar([_collapsed(r) for r in t_runs], [_collapsed(r) for r in c_runs]),
        "treat_summary": _arm_summary(t_runs, search_budget, None),
        "ctrl_summary": _arm_summary(c_runs, search_budget, None),
        "t_first_99_median_treat": t_f99,
        "t_first_99_median_ctrl": c_f99,
        "t_first_99_ratio": first_ratio,
        "first_crossing_penalty_ok": (first_ratio is not None and first_ratio <= 1.10),
    }


def evaluate_h1_conjunctive(contrast_with_holm: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the locked same-candidate conjunctive H1 confirmation criterion."""
    csum = contrast_with_holm["cand_summary"]
    holm_ok = float(contrast_with_holm["holm_p"]) < 0.05
    speed_ok = bool(contrast_with_holm["meets_20pct_point"])
    collapse_ok = float(csum["collapse_rate"]) <= 0.05
    dnf_ok = float(csum["dnf_or_failure_rate"]) <= 0.10
    return {
        "confirmed": bool(holm_ok and speed_ok and collapse_ok and dnf_ok),
        "holm_p_lt_0_05": holm_ok,
        "median_reduction_ge_20pct": speed_ok,
        "upper_ci_lt_0_80": bool(contrast_with_holm["meets_20pct_upper_ci"]),
        "collapse_rate_le_5pct": collapse_ok,
        "dnf_rate_le_10pct": dnf_ok,
    }
