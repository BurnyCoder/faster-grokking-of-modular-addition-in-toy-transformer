# Master Research Learnings Log (`reports/experiments/learnings.md`)

**Last Updated:** 2026-12-30

---

## 1. Learnings from Literature, SoTA & Standardized-Methods Reviews (Stage 0)
- **True Published Record-Holders:** Reading 23 papers in full revealed that **Go-MUON** (Che, 2026, `arXiv:2608.09763`) holds the fastest full-batch step record (220–290 steps on 3L SwiGLU mod-103/107, 50% split, 1 seed, with late post-grok collapse), **Clip to Grok** (`Lion + Per-Row L2 Clip + Sphere Init`, `NiftyliuS/cliptogrok`) holds the fastest large-$n$ Power 2L `add-p97` BS=512 record (570 steps, $n=100$), and **Muon + `log1p`-CE** (Janati et al., 2026, `arXiv:2608.07436`) holds the published zero-collapse record on unnormalized Nanda 1L $p=113$ 30% (5,400 steps median vs. 8,300 for `AdamW wd=3.0`).
- **Critical Confounders & Traps Avoided:**
  1. Never mix `project_to_sphere` initialization with standard initialization (`Track 1A` vs. `Track 2` separation).
  2. Never evaluate only top-5 Fourier modes on spectral optimizers (`Muon`/`Go-MUON` form distributed all-frequency circuits).
  3. Always disable TF32 on Blackwell/Ampere GPUs (`2611.03156` §S6.1) so 10-bit mantissa truncation never masquerades as `float32` CE failure.

## 2. Learnings from Code, Math & Security Audits (Adversarial Reviews #1 & #2)
- **Upstream Library Pitfalls Caught Empirically:**
  - `lion_pytorch.Lion(..., decoupled_weight_decay=True)` divides `wd` by `init_lr`, zeroing weights on step 1 at `wd=1.0`; `decoupled_weight_decay=False` is the true standard decoupled WD `1 - lr * wd`.
  - `emerging_optimizers.Muon(..., scale_mode="spectral")` uses $\sqrt{\max(m, n)}$ (11.3×–22.6× inflated vs. Jordan's `shape_scaling` $\sqrt{\max(1, m/n)}$), and `EOAdaptiveMuon` (`NorMuon`) applies `_apply_muon_scale` *after* moment2 normalization so its inner orthogonalizer must remain unscaled (`"unit"`).
  - Even stock `float64` `F.cross_entropy` loses target gradient past margin `36.7`; our integer-gather `accurate_cross_entropy` (`softplus(logsumexp)`) stays exact past margin 50 in `float32` and captures cleanly inside CUDA `CUDAGraph`.
  - Consumer GeForce RTX 5070 `float64` GEMM throughput is ~50× slower than `float32`, and unbatched CUDA cuSOLVER `eigh` on `10x128` is ~4.8× slower than batched CPU `float64` `eigh`. Scale-normalized `float32` covariance (`~1e-7–8e-7` OAS relative error, up to `2.44e-3` perturbation on $P_A$ for heavily spiked Layer-0 activations) + dimension-batched exact `float64` `eigh` (`2.21e-9` parity) sped up `Go-MUON` to `48.48 ms/step`.
  - **Adversarial Review #3 (`review_03_stage1.md`) Catches:** Fixed `GoMuonOptimizer.load_state_dict()` silently casting `B_bar` to `float32` via PyTorch's base optimizer (restoring `0.0` bit-for-bit resume parity), switched `drop_latch` to immediate per-step post-crossing checking for zero missed $H_2$ collapses, corrected random-init flat-embedding-spectrum interpretation in Panel C, and added symmetric Rev. 3 Pre-Confirmation Grid Amendment before Stage 2.

## 3. Learnings from Stage 1 Pilot (`S1-01` & Diagnostic Probes on `seed=101`)
See [`stage1/learnings.md`](stage1/learnings.md) for the full experimental debug trail (including transparent disclosure of the initial aborted Rev. 2 in-grid `170328.log` run). Key findings:
1. **Unnormalized Nanda 1L Requires Wider `RowClip` & Higher Spectral WD Than Rev. 2 Grid:** The Rev. 2 in-grid pilot (`c=1.75, wd=0.05`) stalled at `87.45%`; exploratory probes indicated `c=4.0, wd=0.25, aux_lr=4e-3, aux_wd=0.8` unlocked rapid generalization (`T_s95=610`, `T_f99=1,460`, `0` collapses) without capping Fourier neuron norms. All Stage 2/3 baselines receive symmetric access to this Rev. 3 grid on `{101, 102, 103}` to formally test `RowClip` vs. `noclip` with persisted JSON.
2. **Spectral Decoupled Weight Decay Equilibrium Law:** Because spectral updates have fixed norm $\propto \eta$ independent of $\|W\|$, steady-state norm scales as $\|W\|_{\text{eq}} \propto 1/\lambda$ (independent of $\eta$). Excessive $\lambda \ge 0.5$ erodes the Fourier circuit even as `train_loss` keeps falling (independently flagged by `float64` linear probe degradation).
3. **[`Go-MUON`](https://arxiv.org/abs/2608.09763) Learns Distributed All-56-Frequency Circuits:** Logged `S1-01` JSON confirms task-aligned 2D `(k,k)` logit power share surged from `0.03%` (step 0) to `52.8%` (step 10,000) with `k5 = 12.3%`, `k10 = 90.7%`, `k20 = 100.0%` (`K_95 = 11`), confirming Review #1's warning against naive top-5 DFT metrics.
4. **Constant-LR Equilibrium Ripple (`98.60%–99.79%`):** Although logged `S1-01` had **0 collapses (`<95%`)** over 10,000 steps and `T_sustained_95 = 610` (`30.97 s`), 13 of 215 post-crossing evaluations dipped `0.01–0.40` pp below `99.00%` (`T_sustained_99 = DNF`).

## 4. Learnings from Stage 2 Baselines & Controls (`28` Runs on `seed=101`, Audited in [`review_04_stage2.md`](../reviews/review_04_stage2.md))
See [`stage2/learnings.md`](stage2/learnings.md) for complete details:
1. **Goldilocks Tuning Avoided Strawmen:** `AdamW (lr=3e-3, wd=3.0)` (`T_s99=3,100`, `34.53 s`) crushed canonical `lr=1e-3` (`DNF`), and adding `RowClip (c=4.0)` cut steps `21.0%` (`2,450`) and wall-clock `19.2%` (`27.91 s`, `0` collapses). Symmetric Rev. 3 `Muon (PolarExp-5, lr=0.04, wd=0.2)` hit `T_s99=2,200` (`59.59 s`, `100.0%`, `0` collapses), `3.00×` faster in steps / `2.74×` in wall-clock than Janati's `NS-5 (lr=0.02)` (`6,600` / `163.30 s`).
2. **Causal Proof of $H_2$ & Common-Mode Drift Metric Upgrade:** On `Muon`, `log1p`-CE cured `172` collapsed eval steps (`12` episodes; `12.52%` trough, `99.37%` `float64` linear probe) down to `0`. On `Go-MUON (Exact SVD)`, `stock fp32 CE` held `T_s99=510` over 5k steps while uncentered `(k,k)` share fell `10×` (`52.4% → 5.1%`), consistent with common-mode logit drift (now directly measured via class-centered Fourier diagnostics in `metrics.py`).
3. **Universal Circuit Dichotomy:** `AdamW`/`Lion`/`SOAP`/`GradNorm` (`n=9`) formed sparse circuits (`K_95=2–3`, `N_eff=1.39–4.68`, `83.6%–99.9%` `(k,k)` share) vs. `log1p`/`fp64`-CE polar-orthogonalized `Muon`/`Lean5`/`Go-MUON` (`n=7`) forming dense all-frequency ensembles (`N_eff=47.0–55.8`, `50.4%–63.9%` share; `stock_ce` exceptions: `Muon+stock` `N_eff=32.0`, `Go-MUON+stock` `fam=6.1%`).
4. **Preliminary `H_3a` Per-Step Latency Speedup:** Polar Express-5 ran `1.67×` faster/step than exact SVD (`50.17` vs `83.84 ms/step`, `W_s95` `1.43×` faster), while lagging `+16.7%` on `T_f99` (`W_s99=DNF` for both; formal $N=5$ test deferred to Stage 5).
