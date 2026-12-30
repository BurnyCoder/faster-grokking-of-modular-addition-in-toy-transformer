# Live Project Progress Report (`reports/progress.md`)

**Timestamp:** 2026-12-30 20:58 CET  
**Overall Completion:** ~48% (Stages 1 & 2 complete with `29` official runs, 5 checkpoints live in Hugging Face Collection; running Stage 2 Adversarial Review #4 and launching Stage 3 Candidate B pool)

## What Is Done
- **Phases 0 & 1 Complete:** Full-text review of 23 papers, pre-registration (Rev. 2 + symmetric Rev. 3 grid amendment), core package `src/fastgrok/`, live dashboard, automated regeneration script, 28/28 passing pytest tests, and Adversarial Reviews #1–#3 (PRs #1–#4 merged).
- **Stage 1 (`S1-01`) Complete & Published:** Candidate A (`Go-MUON PolarExp-5 + RowClip c=4.0 + log1p-CE`): `T_s95=610` (`30.97 s`), `T_f99=1,460`, `0` collapses, `T_s99=DNF` (`min=98.60%`, `final=99.47%`).
- **Stage 2 (`28` Runs Complete on `seed=101`, Synced to HF Collection):**
  - **Anti-leakage passed (`S2-01`):** Random-label test acc `1.09%` (`train=100%`).
  - **Causal $H_2$ Proof (`Muon`):** `log1p`-CE cured `172` collapsed eval steps (`12` episodes; `12.52%` trough, `99.37%` `float64` linear probe) down to **`0` collapses** (`T_s99=2,200`, `59.59 s`, `100.0%` final, matching `fp64-CE` at `2,050`).
  - **Nuanced `Go-MUON Exact SVD + stock-CE` Result:** Achieved `T_s99=510` (`45.30 s`) over 5k steps while uncentered `(k,k)` Fourier share fell `10×` (`52.4% → 5.1%`), consistent with common-mode logit drift (now directly measured via class-centered Fourier metrics in `metrics.py`; 50k-step test in Stage 6).
  - **Preliminary `H_3a` Per-Step Latency Speedup ($N=1$):** Polar Express-5 ran **`1.67×` faster/step** than Exact SVD (`50.17` vs `83.84 ms/step`, `W_s95` `1.43×` faster), while lagging `+16.7%` on `T_f99` (`W_s99=DNF` for both; formal $N=5$ test in Stage 5).
  - **Wall-Clock Leader So Far:** `AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0)` hit **`T_s99=2,450` in `27.91 s`** (`0` collapses; `-21.0%` steps / `-19.2%` wall-clock vs. Goldilocks `AdamW` at `3,100` / `34.53 s`).
  - **Universal Circuit Dichotomy:** `AdamW`/`Lion`/`SOAP`/`GradNorm` (`n=9`) formed sparse circuits (`K_95=2–3, N_eff=1.39–4.68`) vs. `log1p`/`fp64`-CE polar-orthogonalized `Muon`/`Lean5`/`Go-MUON` (`n=7`) forming dense all-frequency ensembles (`N_eff=47.0–55.8`; `stock_ce` exceptions noted).

## What Is Running Now
- Finalizing Adversarial Review #4 fixes ([review_04_stage2.md](reviews/review_04_stage2.md)), merging PR #5, and launching **Stage 3 (`Candidate B` curvature-free spectral + `RowClip` pool, remaining fair Stage 2 baseline grids, Track 1B losses, and uniform 3-seed `{101, 102, 103}` gate)**!

## Resource & Cost Telemetry
- **GPU:** NVIDIA GeForce RTX 5070 Laptop GPU (8,151 MiB VRAM) — logged peak VRAM `0.33 GB` (`334.1 MiB`, `4.1%`), compute utilization `31%–67%`
- **CPU / RAM:** AMD Ryzen 7 260 (`~39%` CPU), `31.3 GB` system RAM (`2.11 GB` max process RSS)
- **Cloud Cost Spent:** \$0.00 (100% local GPU)
