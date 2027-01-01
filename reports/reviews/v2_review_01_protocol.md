# Independent Adversarial Review #1 (Campaign v2 Protocol & Run Matrix)

**Date:** 2027-01-01  
**Reviewer Posture:** Skeptical NeurIPS methodology reviewer (pre-execution audit before any v2 code or training runs exist)  
**Targets Reviewed:** [preregistration-v2.md](../preregistration-v2.md), [runs-v2.md](../runs-v2.md)

## Verdict: Minor Revision Required Before Code Freeze (4 Precision Fixes Identified)

The v2 protocol cleanly resolves the major structural defects of the v1 screening archive: it separates disjoint seed blocks (`{101..103}` → `{101..105}` → `{0..19}` → `{50..54}` → `{200..219}`), freezes the reference two-layer architecture (`grokfast`) alongside cross-architecture bridges (`local_preln`, `openai_postln`), certifies identical initial weights and splits via SHA-256 hashes, specifies periodic atomic crash recovery, and separates algorithmic vs. systems timing into an interleaved thermal-monitored benchmark.

Four subtle statistical and experimental flaws must be patched before freezing the protocol:

### Issue 1 (Major — Statistical): Conditioning Paradox in $H_2$ Paired Binary Collapse Test
Testing only `post_cross_collapse = (t_first_99 is not None) and collapsed` via McNemar can paradoxically reward a broken method that *never crosses 99%* (`0` collapses!).
- **Required Fix:** Lock **two** co-primary paired binary endpoints over the complete $N=20$ common risk set:
  1. **Unconditional Sustained Retention (`retained_success`):** `(t_sustained_99 is not None) and (not collapsed)`, tested with exact two-sided McNemar.
  2. **Unconditional Post-Crossing Collapse (`post_cross_collapse`):** `(t_first_99 is not None) and collapsed`, tested with exact two-sided McNemar alongside the crossing rate, full 7-category multinomial distribution, and clearly labeled conditional collapse rate among crossers.

### Issue 2 (Major — Statistical): Degenerate BCa Bootstrap & Censored Median Ratios
When an arm has $\ge 50\%$ DNF/failure (marginal median is censored at `search_budget + 1`) or when paired values are heavily tied, BCa jackknife acceleration can divide by zero, and dividing a censored value by a finite median produces a meaningless ratio.
- **Required Fix:** Make the 10,000-resample paired **percentile** bootstrap 95% CI the guaranteed non-degenerate interval (reporting BCa only when jackknife variance is strictly positive), and report $R$ as `"censored / unresolved"` whenever either arm's marginal median is censored, relying on paired Wilcoxon, paired win rate, and common-horizon RMST in that regime.

### Issue 3 (Moderate — Experimental Design): Matched Decay in Two-Layer Clipping Screen
In v1 Stage 4, clipped two-layer AngularMuown used `wd=0.25` while unclipped used `wd=0.10`, preventing isolation of clipping.
- **Required Fix:** Require `v2_s4r_power` and `v2_s5_01_ablations` to pair `row_clip_max_norm=1.75` vs `None` at **identical** `(lr, wd, aux_lr, aux_wd)` for both Candidate A and Candidate B.

### Issue 4 (Minor — Timing Attribution): Per-Step Monitoring Sync vs. Dedicated Timing Harness
Because `trainer.py` executes `_training_accuracy` and `require_finite` after every update, `train_wall_s` in monitored v2 runs includes one CUDA sync per step (equal across arms) and cannot measure zero-sync systems speedups.
- **Required Fix:** Explicitly document in `preregistration-v2.md` §4 and §5 that `train_wall_s` in `S4R`/`S5-01`/`S6` is a monitored per-step-synced training counter (always reported alongside `end_to_end_wall_s` and `W_verified_99`), whereas pure $H_{3a}$/$H_{3b}$ systems speedups are adjudicated exclusively by the dedicated chunk-synced interleaved `scripts/benchmark_timing.py` harness.

## Resolution Status
All 4 fixes are incorporated directly into `reports/preregistration-v2.md` and `reports/runs-v2.md` in this same pre-execution commit.
