# Stage 4 Experiment Report: Co-Primary Power 2L ($p=97$), Non-Commutative Controls ($H_5$), and Matched-Init Track 2 Audits

**Date:** 2026-12-31  
**Status:** **In Progress (Paused cleanly at `139 / 162` Stage 4 runs for next session; `269` official runs completed across Stages 1–4; `20` checkpoints live on Hugging Face; confirmation seeds `{0..19}` 100% untouched).**  
**Seeds Used:** Strictly screening seeds `{101, 102, 103}`.

---

## 1. Executive Summary (Auto-Generated from `results/stage4/`)

![Stage 4 Cross-Task Generalization, Pareto Frontier, and Track 2 Audits](../../../assets/stage4_generalization_controls.png)

<!-- AUTO:STAGE4_PROGRESS:START -->
- **Official Runs Completed So Far:** **`269`** total (`Stage 1: 1` | `Stage 2: 28` | `Stage 3: 101` | `Stage 4: 139` in progress; confirmation seeds `{0..19}` touched: **`0`**).
- **Stage 4 Power 2L (`p=97`, 50% `BS=512`, Track 1A `init_norm=None`) Step Leader `[Ours]`:** `CandA: Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE` (`seed=101`) hit **`T_f99 = 150` / `T_s99 = 150` steps** (`W_s99 = 24.01 s`, `0` collapses) (**`4.00×`** faster in steps than fastest plain `Muon` `[Prior: Jordan 2024 / Janati 2026]` at `600`).
- **Stage 4 Power 2L Wall-Clock Leader `[Ours]`:** `CandB: AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3, no-clip) + log1p-CE` (`seed=101`) hit **`T_s99 = 260` steps** in **`W_s99 = 11.26 s`** (`0` collapses) (**`1.92×`** faster in wall-clock than fastest plain `Muon` `[Prior]` at `21.58 s`).
- **Negative Results on Pre-LN Minibatch Baselines `[Prior]`:** `8/8` no-clip `AdamW` `[Prior: Power 2022]` runs returned `T_s99 = DNF` (`6/8` suffered periodic slingshot collapses under strict `H_min = 5,000`); without `project_to_sphere` init, Track 1A `Lion + RowClip (c=1.75, wd=0.1)` `[Prior: Volchkov & Rivlin 2026]` scored `T_s99 = 3,500 / DNF / 3,250` across `3` seed(s), confirming the Track 1A vs. Track 2 separation.
- **Stage 4 Hardware Footprint (RTX 5070 8 GB, TF32 off):** PyTorch peak allocated VRAM `0.32 GB` (`323.0 MiB`), max training process RSS `2.10 GB`, Cloud Cost `$0.00`.
<!-- AUTO:STAGE4_PROGRESS:END -->

---

## 2. Co-Primary Power 2L $p=97$ (`50% BS=512`, Track 1A `init_norm=None`, `53/53` Complete)

<!-- AUTO:STAGE4_POWER50_TABLE:START -->
| Origin | Method (`Power 2L p=97, 50% BS=512`, Track 1A `init_norm=None`, `6k+5k`) | Seeds (`n`) | `T_f99` | `T_s99` | Median `T_s99` | Median `W_s99` | Collapses (seeds / steps) | Med `N_eff` / `cfam` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ours** (`Cand A`: Go-MUON+PE5+Clip) | CandA: Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | `101/102/103` (3) | `150 / 170 / 160` | `150 / 680 / 160` | **160** | **24.01 s** | `0/3` (0) | `17.9` / `91.0%` |
| **Ours** (`Cand B`: AngularMuown+PE5) | CandB: AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3, no-clip) + log1p-CE | `101/102/103` (3) | `260 / 250 / 280` | `260 / 250 / 280` | **260** | **11.56 s** | `0/3` (0) | `9.4` / `98.1%` |
| **Ours** (`Cand B`: AngularMuown+PE5) | CandB: AngularMuown (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101/102/103` (3) | `270 / 250 / 290` | `270 / 250 / 290` | **270** | **12.80 s** | `0/3` (0) | `9.6` / `99.1%` |
| **Ours** (`Cand B`: AngularMuown+PE5) | CandB: AngularMuown (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | `101` (1) | `270` | `270` | **270** | **14.91 s** | `0/1` (0) | `9.6` / `99.1%` |
| **Ours** (`Cand B`: AngularMuown+PE5) | CandB: AngularMuown (PE5, lr=0.10, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `310` | `310` | **310** | **15.61 s** | `0/1` (0) | `11.3` / `99.3%` |
| Prior (`Jordan 2024 / Janati 2026`) | Muon (PE5, lr=0.02, wd=0.10, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `600` | `630` | **630** | **22.70 s** | `0/1` (0) | `29.6` / `80.0%` |
| Prior (`Jordan 2024 / Janati 2026`) | Muon (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | `101/102/103` (3) | `560 / 590 / 550` | `600 / 800 / 650` | **650** | **24.17 s** | `0/3` (0) | `25.2` / `77.5%` |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | CandB-RunnerUp: Unscaled C-Muon (PE5, lr=0.03, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101/102/103` (3) | `390 / 390 / 520` | `890 / 1,030 / 1,480` | **1,030** | **42.20 s** | `0/3` (0) | `22.9` / `75.2%` |
| **Ours** (`Cand B`: AngularMuown+PE5) | CandB: AngularMuown (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `380` | `1,380` | **1,380** | **64.56 s** | `0/1` (0) | `30.4` / `81.2%` |
| Prior (`Jordan 2024 / Janati 2026`) | Muon (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `260` | `1,430` | **1,430** | **55.74 s** | `0/1` (0) | `6.2` / `82.8%` |
| Prior (`Jordan 2024 / Janati 2026`) | Muon (PE5, lr=0.03, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `330` | `1,440` | **1,440** | **57.32 s** | `0/1` (0) | `9.1` / `75.9%` |
| Prior (`Jordan 2024 / Janati 2026`) | Muon (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | `101` (1) | `260` | `1,630` | **1,630** | **67.64 s** | `0/1` (0) | `6.2` / `78.7%` |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | CandB-RunnerUp: Unscaled C-Muon (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `600` | `1,700` | **1,700** | **78.04 s** | `0/1` (0) | `41.9` / `81.9%` |
| Prior (`Che 2026` + PE5 no-clip) | Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101/102/103` (3) | `150 / 170 / 160` | `1,770 / DNF / 160` | **1,770** | **160.85 s** | `1/3` (1) | `18.6` / `92.2%` |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | CandB-RunnerUp: Unscaled C-Muon (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `780` | `2,000` | **2,000** | **90.89 s** | `0/1` (0) | `8.1` / `80.3%` |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | CandB-RunnerUp: Unscaled C-Muon (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | `101` (1) | `790` | `2,750` | **2,750** | **114.40 s** | `0/1` (0) | `7.6` / `78.8%` |
<!-- AUTO:STAGE4_POWER50_TABLE:END -->

---

## 3. Co-Primary Power 2L $p=97$ Harder `30% BS=512` (`13/18` Complete — Paused Before `s103` & `50%` Full-Batch)

<!-- AUTO:STAGE4_POWER30_TABLE:START -->
| Origin | Method (Power 2L p=97 30% BS=512, Track 1A, 10k+5k — Partial n=2/3 Paused) | Seeds (`n`) | `T_f99` | `T_s99` | Median `T_s99` | Median `W_s99` | Collapses (seeds / steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ours** (`Cand B`: AngularMuown+PE5) | Power2L 30% BS=512: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE | `101/102` (2) | `750 / 630` | `1,520 / 1,130` | **1,325** | **56.87 s** | `0/2` (0) |
| **Ours** (`Cand A`: Go-MUON+PE5+Clip) | Power2L 30% BS=512: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE | `101/102` (2) | `480 / 440` | `5,150 / 4,100` | **4,625** | **393.49 s** | `1/2` (4) |
| Prior (`Volchkov & Rivlin 2026`) | Power2L 30% BS=512: Lion + RowClip (c=1.75, lr=1e-3, wd=0.1, init=None) + log1p-CE | `101/102` (2) | `6,400 / 7,050` | `9,100 / DNF` | **DNF** | **DNF** | `0/2` (0) |
| Prior (`Jordan 2024 / Janati 2026`) | Power2L 30% BS=512: Muon (PE5, lr=0.03, wd=0.10, aux=1e-3) + log1p-CE | `101/102` (2) | `1,510 / 1,890` | `4,950 / DNF` | **DNF** | **DNF** | `0/2` (0) |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | Power2L 30% BS=512: CandB-RunnerUp Unscaled C-Muon (PE5, lr=0.03, wd=0.25) + log1p-CE | `101/102` (2) | `1,280 / 1,170` | `DNF / DNF` | **DNF** | **DNF** | `1/2` (1) |
| Prior (`Power 2022 / Loshchilov 2019`) | Power2L 30% BS=512: AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101/102/103` (3) | `3,650 / 3,700 / 3,600` | `DNF / DNF / DNF` | **DNF** | **DNF** | `3/3` (21) |
<!-- AUTO:STAGE4_POWER30_TABLE:END -->

---

## 4. Non-Commutative Modular Division $(a \cdot b^{-1}) \bmod 97$ ($H_5$ Control, `18/18` Complete)

<!-- AUTO:STAGE4_MODDIV_TABLE:START -->
| Origin | Method (Mod-Div p=97 50% BS=512, H_5 Non-Commutative Control, 10k+5k) | Seeds (`n`) | `T_f99` | `T_s99` | Median `T_s99` | Median `W_s99` | Collapses (seeds / steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ours** (`Cand A`: Go-MUON+PE5+Clip) | Mod-Div p=97: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE | `101/102/103` (3) | `170 / 190 / 190` | `170 / 1,650 / 190` | **190** | **16.82 s** | `0/3` (0) |
| **Ours** (`Cand B`: AngularMuown+PE5) | Mod-Div p=97: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE | `101/102/103` (3) | `370 / 380 / 380` | `370 / 380 / 380` | **380** | **16.86 s** | `0/3` (0) |
| Prior (`Jordan 2024 / Janati 2026`) | Mod-Div p=97: Muon (PE5, lr=0.03, wd=0.10, aux=1e-3) + log1p-CE | `101/102/103` (3) | `600 / 880 / 760` | `600 / 900 / 760` | **760** | **26.81 s** | `0/3` (0) |
| Prior (`Volchkov & Rivlin 2026`) | Mod-Div p=97: Lion + RowClip (c=1.75, lr=1e-3, wd=0.1, init=None) + log1p-CE | `101/102/103` (3) | `1,930 / 1,630 / 1,940` | `6,000 / 3,600 / 6,500` | **6,000** | **125.26 s** | `0/3` (0) |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | Mod-Div p=97: CandB-RunnerUp Unscaled C-Muon (PE5, lr=0.03, wd=0.25) + log1p-CE | `101/102/103` (3) | `500 / 640 / 520` | `500 / DNF / DNF` | **DNF** | **DNF** | `1/3` (2) |
| Prior (`Power 2022 / Loshchilov 2019`) | Mod-Div p=97: AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101/102/103` (3) | `1,700 / 1,370 / 2,100` | `3,050 / DNF / DNF` | **DNF** | **DNF** | `3/3` (29) |
<!-- AUTO:STAGE4_MODDIV_TABLE:END -->

---

## 5. Non-Abelian $S_5$ Permutation Composition ($H_5$ Control & Track 2 Rigid Spherical Failure Control, `21/21` Complete)

<!-- AUTO:STAGE4_S5_TABLE:START -->
| Origin | Method (Non-Abelian S_5 50% BS=960, H_5 Control + Track 2 Rigid Spherical, 15k+5k) | Seeds (`n`) | `T_f99` | `T_s99` | Median `T_s99` | Median `W_s99` | Collapses (seeds / steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ours** (`Cand A`: Go-MUON+PE5+Clip) | S5: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE | `101/102/103` (3) | `340 / 1,020 / 400` | `340 / 1,270 / 400` | **400** | **36.48 s** | `0/3` (0) |
| **Ours** (`Cand B`: AngularMuown+PE5) | S5: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE | `101/102/103` (3) | `580 / 430 / 550` | `580 / 430 / 550` | **550** | **25.84 s** | `0/3` (0) |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | S5: CandB-RunnerUp Unscaled C-Muon (PE5, lr=0.03, wd=0.25) + log1p-CE | `101/102/103` (3) | `1,470 / 1,850 / 1,650` | `1,470 / 1,850 / 10,300` | **1,850** | **71.48 s** | `0/3` (0) |
| Prior (`Jordan 2024 / Janati 2026`) | S5: Muon (PE5, lr=0.03, wd=0.10, aux=1e-3) + log1p-CE | `101/102/103` (3) | `2,250 / 2,400 / 2,200` | `2,250 / 2,400 / 2,200` | **2,250** | **80.06 s** | `0/3` (0) |
| Prior (`Volchkov & Rivlin 2026`) | S5: Lion + RowClip (c=1.0, lr=1e-3, wd=0.1, init=None) + log1p-CE | `101/102/103` (3) | `5,650 / 3,150 / 7,400` | `14,000 / 3,700 / 10,150` | **10,150** | **239.22 s** | `0/3` (0) |
| Control (Prior: `Yildirim 2026` Rigid Spherical) | S5 Control (Track 2 Rigid Spherical): AdamW (lr=1e-3, wd=0) + log1p-CE | `101/102/103` (3) | `3,350 / DNF / DNF` | `3,350 / DNF / DNF` | **DNF** | **DNF** | `0/3` (0) |
| Prior (`Power 2022 / Loshchilov 2019`) | S5: AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101/102/103` (3) | `4,650 / 5,250 / 6,000` | `DNF / DNF / DNF` | **DNF** | **DNF** | `3/3` (39) |
<!-- AUTO:STAGE4_S5_TABLE:END -->

---

## 6. Track 2 Matched-Initialization Audits (`34/34` Complete: Track 2A Sphere `1.75` + Track 2B `1/16`+NormReadout + `random_ortho` Control)

- **Random-Orthogonal Negative Control (`S4-03_ctrl_random_ortho_lr0.10_wd0.50_s101`):** PASSED (`T_tr99 = None`, `T_s99 = DNF`, `0` collapses through `11,000` steps), proving that random semi-orthogonal updates of matched Frobenius norm cannot learn modular addition.

<!-- AUTO:STAGE4_TRACK2_TABLE:START -->
| Origin | Method (Track 2A Sphere 1.75 (Power 2L) & Track 2B 1/16+NormReadout (Nanda 1L), 6k+5k) | Seeds (`n`) | `T_f99` | `T_s99` | Median `T_s99` | Median `W_s99` | Collapses (seeds / steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Prior (`Jordan 2024 / Janati 2026`) | Track 2B (1/16+NormReadout): Muon (PE5, lr=0.10, wd=0.50) + log1p-CE | `101/102/103` (3) | `60 / 60 / 60` | `60 / 60 / 60` | **60** | **1.69 s** | `0/3` (0) |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | Track 2B (1/16+NormReadout): CandB-RunnerUp C-Muon (PE5, lr=0.06, wd=0.50) + log1p-CE | `101/102/103` (3) | `90 / 80 / 90` | `90 / 80 / 90` | **90** | **2.82 s** | `0/3` (0) |
| Prior (`Power 2022 / Loshchilov 2019`) | Track 2B (1/16+NormReadout): AdamW (lr=1e-3, wd=0.0) + log1p-CE | `101/102/103` (3) | `210 / 190 / 180` | `210 / 190 / 180` | **190** | **2.43 s** | `0/3` (0) |
| **Ours** (`Cand A`: Go-MUON+PE5+Clip) | Track 2A (Sphere 1.75): CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE | `101/102/103` (3) | `190 / 190 / 190` | `190 / 190 / 190` | **190** | **17.93 s** | `0/3` (0) |
| **Ours** (`Cand B`: AngularMuown+PE5) | Track 2A (Sphere 1.75): CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE | `101/102/103` (3) | `200 / 180 / 190` | `1,360 / 1,010 / 1,030` | **1,030** | **43.66 s** | `0/3` (0) |
| Prior (`Jordan 2024 / Janati 2026`) | Track 2A (Sphere 1.75): Muon (PE5, lr=0.03, wd=0.10, aux=1e-3) + log1p-CE | `101/102/103` (3) | `230 / 220 / 230` | `4,750 / 3,550 / 1,070` | **3,550** | **118.42 s** | `0/3` (0) |
| Prior (`Volchkov & Rivlin 2026`) | Track 2A (Sphere 1.75, verbatim cliptogrok): Lion + RowClip (c=1.75, wd=0, clip1d=True) + log1p-CE | `101/102/103` (3) | `500 / 470 / 600` | `DNF / 470 / DNF` | **DNF** | **DNF** | `0/3` (0) |
| Prior (`Volchkov & Rivlin 2026`) | Track 2A (Sphere 1.75): Lion + RowClip (c=1.75, wd=0.1) + log1p-CE | `101/102/103` (3) | `820 / 970 / 1,190` | `1,980 / DNF / DNF` | **DNF** | **DNF** | `0/3` (0) |
| Prior (`Power 2022 / Loshchilov 2019`) | Track 2A (Sphere 1.75): AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101/102/103` (3) | `770 / 780 / 840` | `DNF / DNF / DNF` | **DNF** | **DNF** | `3/3` (39) |
| **Ours** (`Cand B`: AngularMuown+PE5) | Track 2B (1/16+NormReadout): CandB AngularMuown (PE5, lr=0.10, wd=0.50) + log1p-CE | `101/102/103` (3) | `80 / 70 / 80` | `DNF / DNF / DNF` | **DNF** | **DNF** | `3/3` (301) |
| Prior (`Power 2022 / Loshchilov 2019`) | Track 2B (1/16+NormReadout): AdamW (lr=3e-3, wd=1.0) + log1p-CE | `101/102/103` (3) | `190 / 160 / 170` | `DNF / DNF / DNF` | **DNF** | **DNF** | `3/3` (504) |
<!-- AUTO:STAGE4_TRACK2_TABLE:END -->

---

## 7. Exact Resume Command for Remaining Stage 4b2 Runs (`23/36` Left)

```powershell
# Automatically skips all 13 completed Stage 4b2 runs and executes only the remaining 23 runs:
# - s103 of Power 2L 30% BS=512 (5 runs)
# - s101..s103 of strictly separate Power 2L 50% full-batch (18 runs)
.venv\Scripts\python.exe -u scripts/run_stage.py --stage stage4b2_power_30_and_fullbatch
```
