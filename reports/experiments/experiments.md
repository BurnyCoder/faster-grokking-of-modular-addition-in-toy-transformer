# Master Experimental Log (`reports/experiments/experiments.md`)

**Last Updated:** 2026-12-30  
**Data Integrity Policy:** All numerical tables below are regenerated automatically from raw JSON artifacts under `results/` via [`scripts/regenerate_all.py`](../../scripts/regenerate_all.py) (zero hand-typed numbers).

---

## Layman Summary of Experiments So Far

We are systematically testing how to make a tiny neural network ("toy Transformer") discover the true circular arithmetic rule behind modular addition—such as $(a + b) \bmod 113$—in as few training steps and as few GPU seconds as possible, without ever forgetting the rule once learned.

- **Stage 1 (`S1-01`, completed on screening seed `101`, tagged `Exploratory / Post-Hoc` under Rev. 3 expanded grid):** We tested our primary curvature-aware spectral candidate (**Candidate A**: [`Go-MUON`](https://arxiv.org/abs/2608.09763) with 5-step [`Polar Express`](https://arxiv.org/abs/2505.16932), lazy $K=4$ `float64` OAS shrinkage, cancellation-resistant [`log1p`-CE](https://arxiv.org/abs/2610.31642), and post-step decoder [per-row $\ell_2$ norm clipping](https://github.com/NiftyliuS/cliptogrok) `c=4.0`, starting from standard unmodified weights) on the canonical bias-free 1-layer [Nanda Transformer](https://arxiv.org/abs/2301.05217) (30% train split, full-batch, 10,000 steps; matching [Janati et al., 2026](https://arxiv.org/abs/2608.07436)). An initial Rev. 2 in-grid run (`c=1.75, wd=0.05, aux_lr=1e-3`; `logs/S1-01_*_170328.log`) stalled at `87.45%` (step `2,000`) / `86.74%` (step `3,150`), motivating our symmetric Rev. 3 Pre-Confirmation Grid Amendment in [`reports/preregistration.md`](../preregistration.md) before Stage 2 begins.
  - **Key Positive Result (Verified in `results/stage1/`):** The network memorized the training set in **40 steps**, achieved **sustained $\ge 95\%$ held-out accuracy at step 610 (`30.97 s`)**, first crossed **$\ge 99\%$ at step 1,460 (`71.76 s`)**, suffered **0 post-grokking collapses (`<95%`)** across all 10,000 steps, and learned a genuine distributed Fourier circuit (task-aligned `(k,k)` power share surging from `2.63%` at step `250` to `52.79%` at step `10,000`, `K_95 = 11`, top-20 restricted accuracy `100.0%`).
  - **Key Nuance / Honest Negative Finding:** Under constant `lr = 0.08`, held-out accuracy ranged from `98.60%` to `99.79%` (`horizon_min = 98.86%`, final `99.47%`), dipping `0.01%–0.40%` below `99.00%` on 13 of 215 post-crossing evaluations (`4` inside `[1460, 6460]`)—so under our strict no-truncation `T_sustained_99` rule, `S1-01` recorded `T_sustained_95 = 610`, `T_first_99 = 1,460`, and `T_sustained_99 = DNF`. Informal `seed=101` diagnostic probes suggested tighter clipping (`c <= 2.5`) caps unnormalized Nanda 1L accuracy while `c=4.0` speeds up `T_first_95`; these hypotheses will be formally tested with persisted JSON in Stage 2 (`Go-MUON noclip`) and Stage 5 (`RowClip` ablation).

---

## Complete Auto-Generated Results Table (From `results/`)

<!-- AUTO:ALL_RUNS_TABLE:START -->
| Run ID | Stage | Track | Task | Method | Seed | T_tr99 | T_s95 | T_f99 | T_s99 | W_s95 / W_s99 | Collapses | Min Post-99 | Final Test | ms/step |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1-01_candA_go_muon_pe5_rowclip_s101` | `stage1` | `1A` | mod_add_nanda (p=113, 30%) | Candidate A: Go-MUON (PolarExp-5, K=4) + RowClip (c=4.0) + log1p-CE | `101` | 40 | 610 | 1,460 | DNF | 30.97s / DNF | 0 | 98.60% | 99.47% | 48.48 |
<!-- AUTO:ALL_RUNS_TABLE:END -->

---

## Per-Stage Experiment Index

| Stage | Subfolder | Scope & Status | Hugging Face Collection Checkpoints |
| :--- | :--- | :--- | :--- |
| **Stage 1** | [`stage1/experiment.md`](stage1/experiment.md) / [`stage1/learnings.md`](stage1/learnings.md) | **Done** — Single-seed screening pilot (`seed=101`) of Candidate A on Nanda 1L $p=113$ (30% full-batch) | [`BurnyCoder/fastgrok-s1-01-candA-go-muon-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s1-01-candA-go-muon-nanda1l-p113) |
| **Stage 2** | *Pending* | Random-label negative control + fast Track 1A baselines & controls on `{101, 102, 103}` | *Pending* |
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
