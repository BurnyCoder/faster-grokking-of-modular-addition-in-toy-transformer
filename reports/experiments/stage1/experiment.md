# Stage 1 Experiment Report: Single-Seed Candidate A Pilot (`S1-01` — `Exploratory / Post-Hoc`)

**Date:** 2026-12-30  
**Run ID:** `S1-01_candA_go_muon_pe5_rowclip_s101` (**Tagged `Exploratory / Post-Hoc` under Rev. 3 Pre-Confirmation Grid Amendment**)  
**Raw Result JSON:** [`results/stage1/S1-01_candA_go_muon_pe5_rowclip_s101.json`](../../../results/stage1/S1-01_candA_go_muon_pe5_rowclip_s101.json)  
**Hugging Face Checkpoint & Card:** [`BurnyCoder/fastgrok-s1-01-candA-go-muon-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s1-01-candA-go-muon-nanda1l-p113)

---

## 1. Objective, Provenance & Methodology

Per `02-order-of-work.md` and [`reports/preregistration.md`](../../preregistration.md), Stage 1 validates **Candidate A** on a single **strictly isolated screening seed (`seed=101`)** before running any baselines or controls (keeping confirmation seeds `{0..19}` completely untouched):

- **Benchmark:** Canonical [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217) modular addition $(a + b) \bmod 113$, 30% train split (`3,830` train / `8,939` held-out test, disjoint verified), full-batch.
- **Architecture:** Bias-free 1-layer causal ReLU Transformer (`d_model=128`, 4 heads, `d_mlp=512`, no LayerNorm, `226,048` parameters; matching [Janati et al., 2026](https://arxiv.org/abs/2608.07436)).
- **Track 1A Initialization:** Standard PyTorch initialization (`init_norm=None`, `row_clip_1d=False`), TF32 strictly disabled (`allow_tf32=False`; [Hampton et al., 2026](https://arxiv.org/abs/2611.03156) §S6.1).
- **Initial Rev. 2 In-Grid Attempt (Disclosed Negative Pilot):** An initial run under the narrow Rev. 2 grid (`c=1.75, wd=0.05, aux_lr=1e-3, aux_wd=0.1`; persisted log `logs/S1-01_candA_go_muon_pe5_rowclip_s101_20261230_170328.log`) memorized in 40 steps, climbed to `87.45%` at step `2,000`, then oscillated down to `86.74%` at step `3,150` (aborted for hyperparameter diagnosis). This motivated the symmetric **Rev. 3 Pre-Confirmation Grid Amendment** ([`reports/preregistration.md`](../../preregistration.md) §6) granting all Stage 2/3 baselines and candidates identical expanded access to `(c, wd, aux_lr, aux_wd)`.
- **Evaluated Candidate A Configuration (`175109` Run):** [`Go-MUON`](https://arxiv.org/abs/2608.09763) (Che, 2026: lazy $K=4$ active-token `float64` OAS shrinkage, $\beta_B=0.97$, momentum $\beta=0.8$, Eq. 35 aspect scaling, 5-step [`Polar Express`](https://arxiv.org/abs/2505.16932) in `float32`, `lr=0.08`, `wd=0.25`) + auxiliary `AdamW` on embeddings/unembed (`aux_lr=4e-3`, `aux_wd=0.8`, $\beta_2=0.98$) + cancellation-resistant [`log1p`-CE](https://arxiv.org/abs/2610.31642) + post-step decoder [Per-Row $\ell_2$ Clipping](https://github.com/NiftyliuS/cliptogrok) (`c=4.0`).
- **Budget & Stability Protocol:** `search_budget=5,000` + mandatory `stability_horizon=5,000` (`total_budget=10,000` steps), evaluated every 10 steps for $t \le 2,000$ and every 50 steps thereafter; mechanistic probes every 250 steps.

---

## 2. Diagnostic Visualization (Auto-Generated from `results/stage1/`)

![Stage 1 Pilot Diagnostics](../../../assets/stage1_pilot_diagnostics.png)

---

## 3. Verified Metrics & Concrete Held-Out Predictions (100% Auto-Generated)

<!-- AUTO:STAGE1_SUMMARY:START -->
- **Provenance Tag:** `Exploratory / Post-Hoc (Rev. 3 expanded screening grid, seed=101)`
- **Memorization (`T_train_99`):** `40` steps (min `train_loss_fp64 = 3.16e-15` at step `170`).
- **Sustained >= 95% (`T_sustained_95` / `W_sustained_95`):** `610` steps (`30.97 s` pure GPU wall-clock).
- **First >= 99% (`T_first_99` / `W_first_99`):** `1,460` steps (`71.76 s`).
- **Sustained >= 99% (`T_sustained_99`):** `DNF` — `13` of `215` post-crossing evaluations (`4` inside `[1460, 6460]`) dipped `0.01–0.40` pp below `99.00%` (post-crossing range `98.60%–99.79%`, horizon min `98.86%`, final `99.47%`).
- **Post-Grok Collapses (`< 95%` after crossing `99%`):** `0` across all `10,000` steps (`collapsed = False`).
- **Mechanistic Verification (`H_4`):** task-aligned `(k,k)` power share surged from `2.63%` (step `250`) to `52.79%` (step `10,000`); `family_n_eff = 55.21`, `embed_n_eff = 55.75 / 56`, `K_95 = 11` (`k5 = 12.3%`, `k10 = 90.7%`, `k20 = 100.0%`), `rms_weight_norm = 0.244`, `mean_effective_rank = 96.76 / 128`, `nlm_grad_weight_cos = -0.0523`.
- **Hardware Telemetry:** peak GPU VRAM `0.33 GB` (`334.1 MiB`), process RAM `2.02 GB`, step latency `48.48 ms/step`, total training wall-clock `484.8 s`.
<!-- AUTO:STAGE1_SUMMARY:END -->

### Concrete Held-Out Model Outputs vs. Ground Truth (`results/stage1/`)

<!-- AUTO:STAGE1_SAMPLES:START -->
| Input Prompt | Model Prediction | Ground Truth | Top-1 Prob | Match |
| :--- | :---: | :---: | :---: | :---: |
| `41 + 81 (mod 113) = 9` | `9` | `9` | `1.0000` | OK |
| `16 + 33 (mod 113) = 49` | `49` | `49` | `1.0000` | OK |
| `94 + 13 (mod 113) = 107` | `107` | `107` | `1.0000` | OK |
| `39 + 21 (mod 113) = 60` | `60` | `60` | `1.0000` | OK |
| `45 + 18 (mod 113) = 63` | `63` | `63` | `1.0000` | OK |
| `29 + 41 (mod 113) = 70` | `70` | `70` | `1.0000` | OK |
<!-- AUTO:STAGE1_SAMPLES:END -->

---

## 4. Cost Telemetry
- **Cloud Cost:** \$0.00 (100% local NVIDIA GeForce RTX 5070 Laptop GPU).
