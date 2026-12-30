# Adversarial Review #4: Stage 2 Baselines & Controls (`28` Runs), Mechanistic Claims, Visuals & Documentation Audit (`reports/reviews/review_04_stage2.md`)

**Date:** 2026-12-30  
**Scope:** Independent NeurIPS-style audit of all `28` Stage 2 artifacts (`results/stage2/*.json`) + Stage 1 (`results/stage1/*.json`), `checkpoints/`, `logs/`, `src/fastgrok/{metrics,optimizers,trainer}.py`, `scripts/run_stage.py`, `scripts/regenerate_all.py`, `assets/stage2_baselines_comparison.png`, and all updated docs (`reports/experiments/stage2/{experiment,learnings}.md`, `reports/experiments/{experiments,learnings}.md`, `reports/runs.md`, `reports/progress.md`, `reports/plan.md`, `README.md`).

---

## Overall Verdict: **CONDITIONAL HOLD → ALL 3 CRITICAL, 6 MAJOR & 6 MINOR FINDINGS RESOLVED BEFORE STAGE 3**

### What Passed Independent Verification
- **Confirmation Seed Isolation (`{0..19}`): 100% INTACT.** Zero confirmation-seed violations across all `89` files in `results/`, `checkpoints/`, and `logs/` (`(train_seed, split_seed) = (101, 101)` everywhere).
- **Auto-Generated Tables Synchronized** across `reports/generated/all_runs_table.md`, `docs/data/runs_summary.json`, `README.md`, `experiments.md`, and `stage2/experiment.md`.
- **Anti-Leakage Control (`S2-01`) Verified:** `T_tr99 = 40`, `final_test_acc = 1.09%` (chance `0.88%`), `family_power_share = 0.48%`.
- **Causal $H_2$ Collapse Cure on `Muon` (`seed=101`) Verified:** `172` collapsed eval steps (`12` episodes), trough `12.52%` at step `2,667` with `float64` linear probe = `99.37%`; `log1p`-CE had `0` collapses (`T_s99 = 2,200`), matching `fp64`-CE (`2,050`, `0` collapses).
- **Direct Checkpoint Verification of `log1p`-CE Common-Mode Hygiene:** All `10` saved `log1p`-CE checkpoints had `common_mode_frac = 0.00%–0.14%` (`0.01%` on `S1-01` and `Go-MUON PE5 no-clip`).

---

## 1. Critical Findings & Resolutions Applied

| ID | Finding | Resolution Applied |
| :-: | :--- | :--- |
| **C1** | **Graph Crime in `stage2_baselines_comparison.png` Panel B:** Mixed verified `T_sustained_99` runs and `T_s99 = DNF` (`T_sustained_95` only) runs on identical Pareto axes, visually exaggerating `Go-MUON` Pareto dominance. | Rebuilt Panel B in `scripts/regenerate_all.py` to plot **strictly verified `T_sustained_99` vs. `W_sustained_99`** only (moving `T_s99 = DNF` `T_s95` onset runs to an explicit non-overlapping text callout). |
| **C2** | **Unmatched Selection-Window Artifact on `Go-MUON + RowClip` (`stage2/experiment.md` §3 #5):** Reported `8.3×` (`108 → 13` dips) over unmatched windows (`[630..10k]` vs `[1460..10k]`) and omitted that `RowClip (c=4.0)` delayed onset (`T_s95: 560 → 610`, `T_f99: 630 → 1,460`) and showed no steady-state advantage in `[2,000..10,000]` (`13/161` vs `10/161` dips, mean `99.40%` vs `99.43%`). | Rewrote `stage2/experiment.md` §3 #5 & `AUTO:STAGE2_SUMMARY` with exact matched-window statistics (`[1460..10k]` and `[2000..10k]`), transparently distinguishing `AdamW + RowClip` (`-21.0%` steps / `-19.2%` wall-clock) from `Go-MUON + RowClip` (flagged for Stage 5 $H_6$ pruning). |
| **C3** | **Unmeasured Common-Mode Logit Attribution & Uncentered Fourier Metric:** `compute_fourier_diagnostics()` ran 2D FFT on uncentered logits without measuring `centered_family_power_share` / `common_mode_power_share`; `stock_ce_rel_grad_err = 0.357` occurred at step `1,500` (not `2,500`, where it was `0.279`), and `log1p`-CE spanned `50.0%–51.8%` (not `50.4%–51.5%`). | Upgraded `src/fastgrok/metrics.py::compute_fourier_diagnostics()` to log both class-centered `centered_family_power_share` and `common_mode_power_share` for Stage 3+; hedged Stage 2 prose accurately and corrected step/range citations. |

---

## 2. Major Findings & Resolutions Applied

| ID | Finding | Resolution Applied |
| :-: | :--- | :--- |
| **M1** | Overclaimed `"H_3a Verified / Confirmed"` on $N=1$ `T_s99 = DNF` runs where Polar Express-5 had `+16.7%` step lag on `T_s95`/`T_f99` (exceeding $H_{3a}$'s `10%` threshold). | Qualified accurately as preliminary $N=1$ per-step latency speedup (`1.67×`, `50.17` vs `83.84 ms/step`; `W_s95` `1.43×`) while noting `W_s99 = DNF` and `+16.7%` step lag pending formal $N=5$ Stage 5 test. |
| **M2** | Incomplete single-seed screening across 6 prior baseline families (`EGD-RSVD`, `SOAP`, `Lion+RowClip`, `OrthoGrad+StableMax`, `Grokfast-EMA`, plus missing 3-seed `{101..103}` gate). | Added all missing fair baseline grids (`SOAP wd∈{1,2,3}`, `EGD-RSVD lr=3e-3 wd=3.0`, `Lion+RowClip c=4.0 wd∈{0.5,1.0,3.0}`, `OrthoGrad+StableMax`, `OrthoGrad+SGD lr=0.2 mom=0.9`, `StableMax+AdamW wd=3.0`, `Grokfast alpha=0.95`) into Stage 3 alongside the Candidate B pool, followed by a uniform 3-seed `{101, 102, 103}` gate before Stage 6. |
| **M3** | Misattributed `AdamW (wd=5.0)` collapse to internal circuit erosion (`stage2/learnings.md`) even though its `float64` linear probe scored **`100.00%`** (`(k,k)` share `98.1%–99.4%`). | Corrected `stage2/learnings.md` to diagnose periodic high-WD slingshot / readout-scale oscillation with an intact internal Fourier circuit (contrasting with `Lion+RowClip c=2.0`'s `83.89%` probe). |
| **M4** | Label pileups, clipped text, duplicate labels, and `xlim(0, 10000)` truncation in `assets/stage2_baselines_comparison.png`. | Rebuilt `plot_stage2_comparison()` with unique concise labels, explicit non-overlapping label offsets, distinct open markers for `stock_ce` controls, paired `Go-MUON SVD log1p-CE` curve, end-of-run stop markers, and honest full `0–15,000` axis in Panel A. |
| **M5** | Six hand-typed numeric discrepancies (`50.18` vs `50.17 ms/step`, sparse `N_eff = 1.39–4.68`, polar range excluding `stock_ce`, `log1p` `50.0%–51.8%`, `AdamW+RowClip` `-19.2%` wall-clock & VRAM `0.33 GB (4.1%)`, `Muon` `2.74×` wall-clock & confounded LR/WD+PE5, `S2-02` `128.4 min`). | Added `AUTO:STAGE2_SUMMARY` in `scripts/regenerate_all.py` and fixed all 6 discrepancies across every document. |
| **M6** | Conflated evaluated steps `<95%` (`172` / `92` / `130`) with discrete collapse episodes (`12` / `12` / `5`), and left post-budget grokkers (`Final Test = 100.0%` with `T_f99 = DNF`) unexplained. | Added `collapse_episodes_after_99` to `src/fastgrok/metrics.py::compute_stability_metrics()`, clarified episode vs. step counts, and documented the 3 post-budget grokkers + `OrthoGrad` divergence (`0.84%` train) / `DNF_tr` (`SGD`). |

---

## 3. Minor Findings Resolved
1. Updated stale Stage 2 progress/To-Do/Layman Summary/title sections across `README.md`, `experiments.md`, `runs.md` (linking all 4 Stage 2 HF repos), and `plan.md`.
2. Added `AUTO:STAGE2_SUMMARY` and side-by-side sample predictions (`Candidate A`, `Muon PE5`, `Random-Label Control`) in `scripts/regenerate_all.py` & `README.md`.
3. Enabled `save_checkpoint=True` on all winning and key `stock_ce` runs in Stage 3+, enforced uniform `search_budget` & `H_min` across Stage 3 `{101..103}` and Stage 6 `{0..19}`, and recorded `maxDecRow = 7.73 / 8.86` to guide `c ∈ {4.0, 6.0, 8.0, None}` screening in Stage 3 Candidate B.
