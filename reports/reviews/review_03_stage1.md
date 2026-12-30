# Adversarial Review #3: Stage 1 Pilot (`S1-01`), Optimizer Acceleration & Documentation Audit (`reports/reviews/review_03_stage1.md`)

**Date:** 2026-12-30  
**Scope:** Independent NeurIPS-style audit of `src/fastgrok/optimizers.py` (`_normalized_gram_fp64`, `inv_fourth_root_spd_batch`, `GoMuonOptimizer`), `src/fastgrok/trainer.py`, `scripts/regenerate_all.py`, `scripts/upload_hf.py`, `assets/stage1_pilot_diagnostics.png`, raw artifact `results/stage1/S1-01_candA_go_muon_pe5_rowclip_s101.json`, `logs/S1-01_*`, and all documentation (`reports/experiments/stage1/{experiment,learnings}.md`, `reports/experiments/{experiments,learnings}.md`, `reports/runs.md`, `reports/progress.md`, `reports/plan.md`, `README.md`, `reports/preregistration.md`).

---

## Overall Verdict: **CONDITIONAL HOLD → ALL 2 CRITICAL, 5 MAJOR & 5 MINOR FINDINGS RESOLVED PRIOR TO STAGE 2**

**What Passed Verification:**
- **Zero reward hacking & strict seed isolation:** Disjoint train/test split (`3,830` / `8,939`), strict no-truncation `T_sustained_99 = DNF` enforcement (not hidden or rounded), exact `seed=101` isolation (confirmation seeds `{0..19}` are 100% untouched across `results/`, `checkpoints/`, `logs/`, and `scripts/run_stage.py`), and `28/28` pytest tests passing.
- **Exact `inv_fourth_root_spd_batch` parity:** On real `S1-01` OAS matrices, batched CPU `float64` `eigh` (`d <= 256`) matches CUDA cuSOLVER `eigh` to **`2.21e-9` relative error**, with exact broadcasting math (`eigvecs * inv_q.unsqueeze(-2)`).
- **Zero NaN/Inf bugs in `_normalized_gram_fp64`:** Tested on `1e-34`, `1e-36`, all-zeros, `NaN`, and `Inf` inputs—all yield finite outputs cleanly.
- **Honest reporting of `T_sustained_99 = DNF`:** Properly surfaced in `results/stage1/S1-01_*.json`, auto-generated tables, and summaries.

---

## 1. Critical Findings & Resolutions Applied

### **C1 — Undisclosed Preregistration Grid Deviation & Stage 2 Baseline-Asymmetry Risk**
- **Finding:** `S1-01` used `(wd=0.25, c=4.0, aux_lr=4e-3, aux_wd=0.8)` outside the narrow Rev. 2 screening grid (`wd <= 0.1, c <= 2.5, aux_lr <= 1e-3`) without tagging `Exploratory / Post-Hoc` or documenting the initial in-grid `170328.log` stall (`87.45%` at step `2,000`). Keeping Stage 2 baselines restricted to Rev. 2 while Candidate A used expanded settings would bias Stage 2.
- **Resolution:** Explicitly tagged `S1-01` as **`Exploratory / Post-Hoc (expanded grid)`** across all Stage 1 docs and the HF model card, documented the aborted in-grid `170328.log` run transparently, and committed a symmetric **Rev. 3 Pre-Confirmation Grid Amendment** in [`reports/preregistration.md`](../preregistration.md) BEFORE Stage 2 runs (while `{0..19}` remain untouched), granting **all** Stage 2/3 baselines and candidates identical expanded `(c, wd, aux_lr, aux_wd)` coverage on `{101, 102, 103}` with fresh confirmation commitment per §5.

### **C2 — Unpersisted Scout Numbers Violating Zero-Hand-Typed-Numbers Policy**
- **Finding:** Informal `seed=101` diagnostic scout numbers (`2.4×` speedup, `c ∈ {1.25..None}` curve, microbenchmarks) lacked raw JSON files on disk (`results/scouts/` had been deleted), and `1,340 / 610 = 2.20×` rather than `2.4×`.
- **Resolution:** Removed unpersisted scout multipliers (`2.4×`) from headline summaries (`experiments.md`, `progress.md`, `runs.md`) and clearly labeled Stage 1 exploratory tuning notes in `stage1/learnings.md` as informal debugging probes slated for formal JSON-logged reproduction in Stage 2 (`Go-MUON noclip`) and Stage 5 (`RowClip` & systems ablations).

---

## 2. Major Findings & Resolutions Applied

| ID | Finding | Resolution Applied |
| :-: | :--- | :--- |
| **M1** | `GoMuonOptimizer.load_state_dict()` silently truncated `B_bar` from `float64` to `float32` via PyTorch's base `Optimizer.load_state_dict()`, causing `1.31e-5` weight drift after 7 resumed steps. | Saved original `B_bar` tensors before `super().load_state_dict(sd)` and restored them in `torch.float64` on target device. Tightened `test_review2_checkpoint_resume_parity` to assert `B_bar.dtype == torch.float64` and exact weight parity (`max_diff < 1e-6`). |
| **M2** | `_normalized_gram_fp64` had `rel_oas = 7.87e-7` and `rel_P = 2.44e-3` on spiked Layer-0 activations (`N=11,490`), not `"1.68e-7"` / `"identical exact math"`. | Updated docstrings and `learnings.md`/`progress.md` to state the exact measured accuracy (`~1e-7–8e-7` on OAS, up to `2.44e-3` on $P_A$ for spiked Layer-0 activations; `2.21e-9` exact `float64` `eigh` parity); hardened `mat.to(torch.float32)` + empty guard. |
| **M3** | Five hand-typed discrepancies across Stage 1 prose vs. raw JSON (`99.69%` vs actual max `99.79%`, `0.01%–0.14%` vs `0.01%–0.40%`, `~175` vs `215` post-crossing evals, `0.45 GB / 1.5 GB` vs `0.33 GB VRAM / 2.02 GB RAM`, cross-paper `8.9x` headline). | Extended `scripts/regenerate_all.py` to auto-generate the complete Stage 1 summary bullet block (`<!-- AUTO:STAGE1_SUMMARY -->`) directly from `results/stage1/S1-01_*.json` and fixed all 5 numbers across all reports. |
| **M4** | Panel C of `stage1_pilot_diagnostics.png` mislabeled raw 1D DFT $\ell_2$ amplitudes (`8.4–9.6`) as `"Normalized Energy"`, occluded bars with text, and conflated random-init flat 1D embedding spectra (`N_eff=55.57` at step 0) with learned circuits; Panel A hid `T_s99 = DNF` ripples. | Rebuilt `plot_stage1_diagnostics()` in `scripts/regenerate_all.py`: added Panel A zoomed inset (`98.0%–100.2%`, steps `1,400–10,000`) with `T_s95`, `T_f99`, and `search_budget` markers; replaced Panel C with learned mechanistic trajectory from `mech_history` (`(k,k)` power share `0.03% → 52.8%` and `k5`/`k10`/`k20` restricted accuracy). |
| **M5** | Delayed `drop_latch` check only ran at cadence steps (`every 50` past step `2,000`), risking missed short `<50`-step post-grok collapses in Stage 2 $H_2$. | Updated `trainer.py` to evaluate immediately on `drop_latch` at every step once `first_99_seen` is active (on `gpu_resident` full-batch runs), guaranteeing `0%` missed post-grok joint collapses and accurate trough `float64` probing. |

---

## 3. Minor Findings Resolved

1. **Stale `README.md` & `reports/plan.md` sections:** Updated Run Matrix, Installation, To-Do checklist, Candidate A/B descriptions (removing `OrthoGrad` from locked Stage 1/2/3 Candidates A/B per Rev. 2), Mermaid diagram & Glossary (orbit-safe `(k,k)` power share & `K ∈ {5,10,20}` / `K_95`), and removed unused `torch.optim.Muon` mention.
2. **Accurate `optimizers.py` docstring:** Removed misleading `"zero .item() CUDA stalls"` claim for `Go-MUON` (noting refresh-step active-position detection and CPU batched `float64` `eigh`).
3. **Defensive `oas_shrinkage_fp64` / `_normalized_gram_fp64`:** Added `torch.where(bad_denom, eye, ...)` in `oas_shrinkage_fp64` and `mat.numel() == 0` / `<= 1e-37` hardening in `_normalized_gram_fp64`.
4. **Clickable citations:** Added full Markdown URL citations across all Stage 1 reports (`stage1/{experiment,learnings}.md`, `{experiments,learnings}.md`, `runs.md`, `progress.md`).
5. **Hugging Face card & `final_geometry`:** Updated `scripts/upload_hf.py` to render `DNF`, `W_sustained95`, 4-decimal `post_cross_min_test_acc`, and `Exploratory / Post-Hoc` status; preferred pre-step `mech_history[-1]["nlm_grad_weight_cos"]` in `trainer.py`. Re-uploaded updated `S1-01` card to Hugging Face.
