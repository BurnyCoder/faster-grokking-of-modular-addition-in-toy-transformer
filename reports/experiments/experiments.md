# Master Experimental Log (`reports/experiments/experiments.md`)

**Last Updated:** 2026-12-30  
**Data Integrity Policy:** All numerical tables below are regenerated automatically from raw JSON artifacts under `results/` via [`scripts/regenerate_all.py`](../../scripts/regenerate_all.py) (zero hand-typed numbers).

---

## Layman Summary of Experiments So Far

We are systematically testing how to make a tiny neural network ("toy Transformer") discover the true circular arithmetic rule behind modular addition—such as $(a + b) \bmod 113$—in as few training steps and as few GPU seconds as possible, without ever forgetting the rule once learned.

- **Stage 1 (`S1-01`, completed on screening seed `101`, tagged `Exploratory / Post-Hoc` under Rev. 3 expanded grid):** We tested our primary curvature-aware spectral candidate (**Candidate A**: [`Go-MUON`](https://arxiv.org/abs/2608.09763) with 5-step [`Polar Express`](https://arxiv.org/abs/2505.16932), lazy $K=4$ `float64` OAS shrinkage, cancellation-resistant [`log1p`-CE](https://arxiv.org/abs/2610.31642), and post-step decoder [per-row $\ell_2$ norm clipping](https://github.com/NiftyliuS/cliptogrok) `c=4.0`, starting from standard unmodified weights) on the canonical bias-free 1-layer [Nanda Transformer](https://arxiv.org/abs/2301.05217) (30% train split, full-batch, 10,000 steps; matching [Janati et al., 2026](https://arxiv.org/abs/2608.07436)). An initial Rev. 2 in-grid run (`c=1.75, wd=0.05, aux_lr=1e-3`; `logs/S1-01_*_170328.log`) stalled at `87.45%` (step `2,000`) / `86.74%` (step `3,150`), motivating our symmetric Rev. 3 Pre-Confirmation Grid Amendment in [`reports/preregistration.md`](../preregistration.md) before Stage 2 begins.
  - **Key Positive Result (Verified in `results/stage1/`):** The network memorized the training set in **40 steps**, achieved **sustained $\ge 95\%$ held-out accuracy at step 610 (`30.97 s`)**, first crossed **$\ge 99\%$ at step 1,460 (`71.76 s`)**, suffered **0 post-grokking collapses (`<95%`)** across all 10,000 steps, and learned a genuine distributed Fourier circuit (task-aligned `(k,k)` power share surging from `2.63%` at step `250` to `52.79%` at step `10,000`, `K_95 = 11`, top-20 restricted accuracy `100.0%`).
  - **Key Nuance / Honest Negative Finding:** Under constant `lr = 0.08`, held-out accuracy ranged from `98.60%` to `99.79%` (`horizon_min = 98.86%`, final `99.47%`), dipping `0.01%–0.40%` below `99.00%` on 13 of 215 post-crossing evaluations (`4` inside `[1460, 6460]`)—so under our strict no-truncation `T_sustained_99` rule, `S1-01` recorded `T_sustained_95 = 610`, `T_first_99 = 1,460`, and `T_sustained_99 = DNF`.
- **Stage 2 (`28` runs completed on `seed=101`, audited in [`review_04_stage2.md`](../reviews/review_04_stage2.md)):** Tested the mandatory random-label anti-leakage control (`S2-01`: passed at `1.09%` test acc) and 27 Track 1A/1B baselines & controls from identical initial weights $W_0$:
  - **Key Positive Results:** On `Muon (PolarExp-5)`, `log1p`-CE cured `172` collapsed eval steps (`12` episodes, trough `12.52%`, `float64` probe `99.37%`) down to **`0` collapses** (`T_s99 = 2,200`, `59.59 s`, matching `fp64`-CE at `2,050`); `AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0)` cut `T_s99` by `21.0%` (`3,100 → 2,450`) and wall-clock by `19.2%` (`34.53 s → 27.91 s`, `0` collapses); and polar-orthogonalized optimizers vs. adaptive/coordinate optimizers revealed a clean Fourier circuit dichotomy (`N_eff = 47.0–55.8` vs. `1.39–4.68`).
  - **Key Negative / Nuanced Results:** On `Go-MUON`, `RowClip (c=4.0)` delayed onset (`T_f99: 630 → 1,460`) with no steady-state `[2,000..10,000]` gain (`13/161` vs. `10/161` dips); Polar Express-5 ran `1.67×` faster/step than exact SVD (`50.17` vs `83.84 ms/step`) but lagged `+16.7%` on `T_f99` (`W_s99 = DNF` for both); and canonical `AdamW (lr=1e-3)`, `Grokfast-EMA`, `OrthoGrad`, `StableMax`, and `EGD-RSVD (lr=1e-3)` DNF'd within `10,000` steps (remaining baseline grids added to Stage 3).

---

## Complete Auto-Generated Results Table (From `results/`)

<!-- AUTO:ALL_RUNS_TABLE:START -->
| Run ID | Stage | Track | Task | Method | Seed | T_tr99 | T_s95 | T_f99 | T_s99 | W_s95 / W_s99 | Collapses | Min Post-99 | Final Test | ms/step |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1-01_candA_go_muon_pe5_rowclip_s101` | `stage1` | `1A` | mod_add_nanda (p=113, 30%) | Candidate A: Go-MUON (PolarExp-5, K=4) + RowClip (c=4.0) + log1p-CE | `101` | 40 | 610 | 1,460 | DNF | 30.97s / DNF | 0 | 98.60% | 99.47% | 48.48 |
| `S2-01_ctrl_random_label_candA_s101` | `stage2` | `control` | random_label_nanda (p=113, 30%) | Control: Random-Label Anti-Leakage (Candidate A) | `101` | 40 | DNF | DNF | DNF | DNF / DNF | 0 | — | 1.09% | 49.59 |
| `S2-02_adamw_lr1e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101` | 280 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.35% | 11.33 |
| `S2-02_adamw_lr1e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=1e-3, wd=3.0) + log1p-CE | `101` | 310 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.35% | 11.07 |
| `S2-02_adamw_lr3e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=3e-3, wd=3.0) + log1p-CE | `101` | 180 | 3,100 | 3,100 | 3,100 | 34.53s / 34.53s | 0 | 99.66% | 100.00% | 12.33 |
| `S2-02_adamw_lr3e-3_wd5.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=3e-3, wd=5.0) + log1p-CE | `101` | 570 | DNF | 1,840 | DNF | DNF / DNF | 92 | 69.57% | 99.97% | 12.93 |
| `S2-02_adamw_rowclip_c4.0_lr3e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW + RowClip (c=4.0, init=None) + log1p-CE | `101` | 120 | DNF | DNF | DNF | DNF / DNF | 0 | — | 100.00% | 11.72 |
| `S2-02_adamw_rowclip_c4.0_lr3e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0, init=None) + log1p-CE | `101` | 180 | 2,450 | 2,450 | 2,450 | 27.91s / 27.91s | 0 | 99.52% | 100.00% | 12.33 |
| `S2-02_egd_rsvd36_lr1e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | EGD-RSVD (r=36) + AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101` | 210 | DNF | DNF | DNF | DNF / DNF | 0 | — | 1.32% | 57.41 |
| `S2-02_go_muon_pe5_noclip_lr0.08_wd0.25_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Go-MUON (PolarExp-5, K=4, no-clip) + log1p-CE | `101` | 40 | 560 | 630 | DNF | 29.22s / DNF | 0 | 97.04% | 98.81% | 50.17 |
| `S2-02_go_muon_svd_noclip_lr0.08_wd0.25_log1p_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Go-MUON (Exact SVD, K=4, no-clip) + log1p-CE | `101` | 40 | 480 | 540 | DNF | 41.71s / DNF | 0 | 98.34% | 99.42% | 83.84 |
| `S2-02_go_muon_svd_noclip_lr0.08_wd0.25_stockce_s101` | `stage2` | `control` | mod_add_nanda (p=113, 30%) | Control: Go-MUON (Exact SVD, K=4, no-clip) + stock fp32 CE | `101` | 40 | 440 | 510 | 510 | 38.93s / 45.30s | 0 | 99.09% | 99.68% | 81.28 |
| `S2-02_gradnorm_adamw_lr1e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | GradNorm + AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101` | 330 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.44% | 11.66 |
| `S2-02_gradnorm_adamw_lr3e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | GradNorm + AdamW (lr=3e-3, wd=3.0) + log1p-CE | `101` | 200 | 6,100 | 6,200 | 6,200 | 76.15s / 77.40s | 0 | 99.62% | 100.00% | 13.33 |
| `S2-02_grokfast_ema_lr1e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Grokfast-EMA (a=0.98, l=2.0) + AdamW (wd=1.0) + log1p-CE | `101` | 1,470 | DNF | DNF | DNF | DNF / DNF | 0 | — | 1.12% | 11.43 |
| `S2-02_grokfast_ema_lr3e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Grokfast-EMA (a=0.98, l=2.0) + AdamW (lr=3e-3, wd=3.0) + log1p-CE | `101` | 620 | DNF | DNF | DNF | DNF / DNF | 0 | — | 2.96% | 11.94 |
| `S2-02_lean5_lr0.04_wd0.2_alr4e-3_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Lean5 (unit scale, lr=0.04, wd=0.2) + log1p-CE | `101` | 70 | 2,800 | 3,000 | 3,000 | 70.05s / 74.88s | 0 | 99.38% | 100.00% | 24.78 |
| `S2-02_lion_noclip_lr3e-4_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Lion (no-clip, lr=3e-4, wd=1.0) + log1p-CE | `101` | 820 | DNF | DNF | DNF | DNF / DNF | 0 | — | 96.03% | 12.10 |
| `S2-02_lion_rowclip_c2.0_lr1e-3_wd0.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Lion + RowClip (c=2.0, init=None) + log1p-CE | `101` | 250 | DNF | 8,000 | DNF | DNF / DNF | 130 | 7.45% | 99.24% | 13.48 |
| `S2-02_lion_rowclip_c4.0_lr1e-3_wd0.1_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Lion + RowClip (c=4.0, lr=1e-3, wd=0.1, init=None) + log1p-CE | `101` | 250 | DNF | DNF | DNF | DNF / DNF | 0 | — | 99.02% | 12.54 |
| `S2-02_muon_ns5_lr0.02_wd0.1_alr1e-3_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Muon (NS-5, lr=0.02, wd=0.1, aux=1e-3) + log1p-CE | `101` | 90 | 6,300 | 6,600 | 6,600 | 155.98s / 163.30s | 0 | 99.07% | 100.00% | 24.87 |
| `S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_fp64ce_s101` | `stage2` | `control` | mod_add_nanda (p=113, 30%) | Control: Muon (PolarExp-5) + exact fp64-CE | `101` | 50 | 1,870 | 2,050 | 2,050 | 49.28s / 53.87s | 0 | 99.46% | 100.00% | 25.90 |
| `S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Muon (PolarExp-5, lr=0.04, wd=0.2, aux=4e-3) + log1p-CE | `101` | 50 | 2,100 | 2,200 | 2,200 | 56.88s / 59.59s | 0 | 99.02% | 100.00% | 26.26 |
| `S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_stockce_s101` | `stage2` | `control` | mod_add_nanda (p=113, 30%) | Control: Muon (PolarExp-5) + stock fp32 CE | `101` | 50 | DNF | 1,880 | DNF | DNF / DNF | 172 | 12.52% | 100.00% | 23.46 |
| `S2-02_orthograd_adamw_lr1e-2_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | OrthoGrad + AdamW (lr=1e-2, wd=0) + log1p-CE | `101` | 110 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.91% | 14.50 |
| `S2-02_orthograd_adamw_lr3e-3_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | OrthoGrad + AdamW (lr=3e-3, wd=0) + log1p-CE | `101` | 210 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.23% | 13.92 |
| `S2-02_orthograd_sgd_lr3e-2_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | OrthoGrad + SGD (lr=3e-2, wd=0) + log1p-CE | `101` | DNF | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.79% | 13.63 |
| `S2-02_soap_lr3e-3_wd0.5_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | SOAP (lr=3e-3, wd=0.5) + log1p-CE | `101` | 60 | 5,550 | 5,700 | 5,700 | 356.92s / 365.96s | 0 | 99.43% | 100.00% | 61.51 |
| `S2-03_stablemax_adamw_lr3e-3_wd0_s101` | `stage2` | `1B` | mod_add_nanda (p=113, 30%) | StableMax + AdamW (lr=3e-3, wd=0) | `101` | 440 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.29% | 10.75 |
<!-- AUTO:ALL_RUNS_TABLE:END -->

---

## Per-Stage Experiment Index

| Stage | Subfolder | Scope & Status | Hugging Face Collection Checkpoints |
| :--- | :--- | :--- | :--- |
| **Stage 1** | [`stage1/experiment.md`](stage1/experiment.md) / [`stage1/learnings.md`](stage1/learnings.md) | **Done** — Single-seed screening pilot (`seed=101`) of Candidate A on Nanda 1L $p=113$ (30% full-batch) | [`BurnyCoder/fastgrok-s1-01-candA-go-muon-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s1-01-candA-go-muon-nanda1l-p113) |
| **Stage 2** | [`stage2/experiment.md`](stage2/experiment.md) / [`stage2/learnings.md`](stage2/learnings.md) | **Done (28 runs, `seed=101`)** — Random-label control + all Track 1A/1B baselines & `H_2`/`H_3a` controls | [`Muon PE5`](https://huggingface.co/BurnyCoder/fastgrok-s2-muon-pe5-nanda1l-p113), [`SOAP`](https://huggingface.co/BurnyCoder/fastgrok-s2-soap-nanda1l-p113), [`Go-MUON noclip`](https://huggingface.co/BurnyCoder/fastgrok-s2-go-muon-noclip-nanda1l-p113), [`Lion+Clip`](https://huggingface.co/BurnyCoder/fastgrok-s2-lion-rowclip-nanda1l-p113) |
| **Stage 3** | *Pending* | Candidate B screening pool + Track 1B losses (`StableMax`, `Harmonic`, `R2G`) | *Pending* |
| **Stage 4** | *Pending* | Power 2L $p=97$ (BS=512 & Full-batch), $S_5$ & Mod-Div controls, Track 2 matched init | *Pending* |
| **Stage 5** | *Pending* | Causal component ablations (`{101..105}`), Polar Express $K$ frontier, `CUDAGraph` systems ablation | *Pending* |
| **Stage 6** | *Pending* | Paired 20-seed confirmatory sweeps (`seeds 0..19`) + 50k $H_2$ stress test + 2D Goldilocks sensitivity | *Pending* |

---

## Key Terms Explained (Layman & Expert)

- **`T_tr99` (Memorization Step):** First step where training accuracy hits $\ge 99\%$ (the network memorized its training flashcards).
- **`T_s95` / `T_s99` (Sustained Grokking Step):** Earliest step $t \le \text{search\_budget}$ where held-out test accuracy hits $\ge 95\%$ (or $\ge 99\%$) and **never drops below that bar** at any evaluation over the entire mandatory verification horizon $[t, t + H_{\min}]$.
- **`W_s95` / `W_s99` (CUDA-Synced Wall-Clock Seconds):** Pure GPU training time (excluding evaluation/diagnostic probes) required to reach `T_s95` / `T_s99`.
- **Orbit-Safe $(k, k)$ Power Share & $N_{\text{eff}}$:** Fraction of non-DC 2D Fourier logit energy lying on the true addition diagonal $(k, k)$ (separating genuine Fourier circuits from lookup memorizers without the orbit-average artifact of Janati et al. `2608.07436` App. L), paired with effective mode count $N_{\text{eff}} = 1 / \sum q_i^2$.
