# Live Project Progress Report (`reports/progress.md`)

**Timestamp:** 2026-12-31 05:59 CET  
**Overall Completion:** ~75% (Stages 1–3 COMPLETE [`130` official runs across `{101, 102, 103}`, `11` checkpoints live in Hugging Face Collection, Independent Adversarial Reviews #1–#5 passed, `30/30` pytest tests green; confirmation seeds `{0..19}` 100% untouched] — **Locked Candidate B Champion: `AngularMuown (PE5, lr=0.10, wd=0.50, no-clip) + log1p-CE` = `450` median steps (`460/450/400`) in `14.29 s` with `0/3` collapses!** Merging PR #6 & launching Stage 4 now.)

## What Is Done
- **Phases 0 & 1 Complete:** Full-text review of 23 papers, pre-registration (Rev. 2 + symmetric Rev. 3 grid amendment), core package `src/fastgrok/`, live dashboard (`http://127.0.0.1:8777`), automated regeneration script, **29/29 passing pytest tests** (including Review #4 class-centered Fourier invariance & discrete collapse episode tests), and Independent Adversarial Reviews #1–#4 (PRs #1–#5 merged).
- **Stage 1 (`S1-01`) Complete & Published:** Candidate A (`Go-MUON PolarExp-5 + RowClip c=4.0 + log1p-CE`): `T_s95=610` (`30.97 s`), `T_f99=1,460`, `0` collapses, `T_s99=DNF` (`min=98.60%`, `final=99.47%`).
- **Stage 2 (`28` Runs Complete on `seed=101`, Synced to HF Collection, PR #5 Merged):**
  - **Anti-leakage passed (`S2-01`):** Random-label test acc `1.09%` (`train=100%`).
  - **Causal $H_2$ Proof (`Muon`):** `log1p`-CE cured `172` collapsed eval steps (`12` episodes; `12.52%` trough, `99.37%` `float64` linear probe) down to **`0` collapses** (`T_s99=2,200`, `59.59 s`, `100.0%` final, matching `fp64-CE` at `2,050`).
  - **Nuanced `Go-MUON Exact SVD + stock-CE` Result:** Achieved `T_s99=510` (`45.30 s`) over 5k steps while uncentered `(k,k)` Fourier share fell `10×` (`52.4% → 5.1%`), consistent with common-mode logit drift (directly tested in `stage3_baselines` via class-centered Fourier metrics and 50k-step Stage 6 stress test).
  - **Preliminary `H_3a` Per-Step Latency Speedup ($N=1$):** Polar Express-5 ran **`1.67×` faster/step** than Exact SVD (`50.17` vs `83.84 ms/step`, `W_s95` `1.43×` faster), while lagging `+16.7%` on `T_f99` (`W_s99=DNF` for both; formal $N=5$ test in Stage 5).
  - **Wall-Clock Leader So Far:** `AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0)` hit **`T_s99=2,450` in `27.91 s`** (`0` collapses; `-21.0%` steps / `-19.2%` wall-clock vs. Goldilocks `AdamW` at `3,100` / `34.53 s`).
  - **Universal Circuit Dichotomy:** `AdamW`/`Lion`/`SOAP`/`GradNorm` (`n=9`) formed sparse circuits (`K_95=2–3, N_eff=1.39–4.68`) vs. `log1p`/`fp64`-CE polar-orthogonalized `Muon`/`Lean5`/`Go-MUON` (`n=7`) forming dense all-frequency ensembles (`N_eff=47.0–55.8`; `stock_ce` exceptions noted).

## What Is Running Now
- **Stage 3/3b/3c COMPLETE (`101` runs, `0` confirmation seeds `{0..19}` touched):**
  - **Locked Candidate B Champion:** `AngularMuown (PE5, lr=0.10, wd=0.50, c_ang=2e-3, no-clip) + log1p-CE` — median **`450` steps (`460 / 450 / 400`, mean `436.7`, `T_f99 == T_s99`)** in **`14.29 s`**, **`0/3` collapses**, `N_eff = 2.11–3.04`, `cfam = 98.8%–99.98%`, `cmode = 0.001%` — beating fastest single published baseline `Muon PE5 (lr=0.10, wd=0.50)` (`1,190` / `31.99 s`) **`2.64×` in steps & `2.24×` in wall-clock**, Goldilocks `SOAP (wd=3.0)` (`1,200` / `65.88 s`) **`2.67×` / `4.61×`**, and stable `AdamW + RowClip (wd=2.0)` (`2,800` / `36.03 s`, `0/3` collapses) **`6.22×` / `2.52×`**!
  - **Runner-Up (`Unscaled C-Muon PE5 [lr=0.06, wd=0.50, no-clip]`):** median `600` (`18.07 s`, `0/3` collapses), surviving Review #5 C2 effective-LR check (`1.98×` faster than `Muon lr=0.10`).
  - **Locked Candidate A (`Go-MUON PE5 [lr=0.04, wd=0.25] + RowClip c=4.0`):** median `1,440` (`75.90 s`, `0/3` collapses).
  - **Paired Common-Mode Proof & Fixed Harmonic Eval:** Exact hyperparameter-paired `Go-MUON SVD` proved `91.8%` peak common-mode drift under `stock_ce` vs. `0.014%` final (`0.331%` max) under `log1p`-CE; fixed Euclidean-eval `Harmonic (n=2)` hit `T_tr99=320, T_f99=430` (`5` late dips, `T_s99=DNF`).
- **Merging PR #6 & Launching Stage 4 Now:** Co-primary Power 2L $p=97$ (`50%` & `30%` BS=512 + `50%` full-batch), non-commutative $S_5$ & modular division $\bmod 97$, Track 2 matched init, and Random-Orthogonal negative control (`{101, 102, 103}`).

## Resource & Cost Telemetry
- **GPU:** NVIDIA GeForce RTX 5070 Laptop GPU (8,151 MiB VRAM) — logged peak VRAM `0.34 GB` (`346.0 MiB`, `4.2%`), compute utilization `31%–69%`
- **CPU / RAM:** AMD Ryzen 7 260 (`~33%–39%` CPU), `31.3 GB` system RAM (`2.12 GB` max process RSS)
- **Cloud Cost Spent:** \$0.00 (100% local GPU)
