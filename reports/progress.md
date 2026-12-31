# Live Project Progress Report (`reports/progress.md`)

**Timestamp:** 2026-12-31 17:07 CET  
**Overall Plan Completion:** **~58% Done / ~42% Remaining** (`253` official screening runs completed across Stages 1–4 on `{101, 102, 103}`; **`14` checkpoints live in Hugging Face Collection**; Independent Adversarial Reviews #1–#5 passed; `30/30` pytest tests green; confirmation seeds **`{0..19}` remain 100% untouched**).

---

## 1. What Is Done
- **Phase 0 & 1 (PRs #1–#3 merged):** Full-text review of 23 papers + 9 repos, Pre-registration (Rev. 2–4), Reviews #1–#2, modular GPU-resident `src/fastgrok/`, live dashboard (`http://127.0.0.1:8777`), `scripts/regenerate_all.py`, `30/30` pytest tests passing.
- **Stages 1–3 (`130` runs on Nanda 1L `p=113` 30% full-batch — PRs #4–#6 merged, `11` HF checkpoints):**
  - **Locked `Cand B [Ours]` (`AngularMuown+PE5+log1p-CE`):** median **`450` steps** (`460 / 450 / 400`, `14.29 s`, `0/3` col, `N_eff = 2.61`, `cfam = 98.9%`) — **`2.64×`** faster in steps & **`2.24×`** faster in wall-clock than `Muon PE5 [Prior]` (`1,190` / `31.99 s`), **`2.67×` / `4.61×`** vs. `SOAP [Prior]` (`1,200` / `65.88 s`), **`6.22×` / `2.52×`** vs. stable `AdamW+RowClip [Prior]` (`2,800` / `36.03 s`).
  - `fp64`-CE parity exact (`2,200` vs. `2,200`); paired common-mode collapse proof (`>6,635×` reduction: `91.8%` → `0.014%`); Reviews #3–#5 passed.
- **Stage 4 Completed Sub-Stages (`123` runs so far; `3` new Power 2L HF checkpoints live):**
  - **`stage4a` (`33/33`) + `stage4b1` (`20/20`) — Power 2L `p=97` (`50% BS=512`, `n=3`, Track 1A `init_norm=None`):**
    - **`Cand A [Ours]` (`Go-MUON+PE5+RowClip c=1.75`):** `150 / 680 / 160` → **median `160` steps** (`24.01 s`, `0/3` col; **`4.06×`** vs. `Muon PE5 [Prior]` at `650`, **`11.06×`** vs. paired no-clip `Go-MUON` at `1,770 / DNF / 160`, `1/3` col).
    - **`Cand B [Ours]` (`AngularMuown+PE5`):** `260 / 250 / 280` → **median `260` steps** (`T_f99 == T_s99`, **`11.56 s`**, `0/3` col; **`2.50×`** faster in steps & **`2.09×`** faster in wall-clock than `Muon PE5 [Prior]`).
    - Negative: `8/8` `AdamW [Prior]` configs DNF/slingshot; Track 1A `Lion+RowClip [Prior]` = `3,500` median.
  - **`stage4d-Nanda` (`16/16`) — `random_ortho` Control & Track 2B (`1/16` + NormReadout, Nanda 1L `p=113`, `n=3`):**
    - `random_ortho` PASSED (`T_tr99 = None`, `DNF`).
    - Matched Track 2B **`Muon PE5 [Prior]`** hit **`60 / 60 / 60` steps (`1.69 s` med, `0/3` col)** (`3.17×` faster than Hampton `AdamW wd=0 [Prior]` at `190` / `2.43 s`); **`Unscaled C-Muon [Ours]`** hit `90` (`2.82 s`, `0/3` col); `AdamW wd=1` & `AngularMuown wd=0.5/aux_wd=1` collapsed (`DNF`) under unit-norm readout + high WD.
  - **`stage4d-Power` (`18/18`) — Track 2A (`project_to_sphere 1.75`, Power 2L `p=97`, `n=3`):**
    - Verbatim `Clip to Grok [Prior]` reproduced (`T_f99 = 500 / 470 / 600`, `T_s99 = DNF / 470 / DNF`); matched **`Cand A [Ours]`** hit **`190 / 190 / 190` steps (`17.93 s`, `0/3` col)**; inflating weights to `1.75` hurt no-clip `AngularMuown` (`1,030`) & `Muon` (`3,550`).
  - **`stage4c` (`36/39` done) — Non-Commutative $H_5$ Controls:**
    - **Mod-Div $\bmod 97$ (`18/18`):** **`Cand A [Ours]`** = **`190` med** (`170 / 1,650 / 190`, `16.82 s`, `0/3` col, `4.00×` vs `Muon`); **`Cand B [Ours]`** = **`380` med** (`370 / 380 / 380`, `16.86 s`, `0/3` col, `2.00×` vs `Muon` `760`, `15.8×` vs `Lion+Clip` `6,000`, `AdamW` `3/3` collapsed); `Unscaled C-Muon [Ours]` fragile (`500 / DNF / DNF`).
    - **Non-Abelian $S_5$ (`18/21`):** **`Cand B [Ours]`** = **`580 / 430`** (`25.84 s / 19.15 s`, `0/2` col, **`~4–5×`** vs `Muon [Prior]` `2,250` med, **`~2.5–3×`** vs published `Clip to Grok` `1,348`); **`Cand A [Ours]`** = **`340 / 1,270`** (`0/2` col); **Rigid Spherical Control (`Yildirim 2603.05228`)** = **`3,350 / DNF / DNF` → median `DNF`** (`2/3` failed).

## 2. What Is Running Right Now
- **Active GPU Task (`stage4c_controls_noncomm`):** Final `3 / 39` runs (`s103` $S_5$ for `Unscaled C-Muon`, `Cand B`, and `Cand A`; **`~12–15 min`** left).

## 3. What Is Not Done Yet / Planned (~42% Remaining, ~12–16 hrs Local GPU + Synthesis)
1. **Final Stage 4 Sub-Stage (`stage4b2_power_30_and_fullbatch`, `36` runs, `~2.5 hrs`):** Power 2L `p=97` `30% BS=512` & strictly separate `50%` full-batch (`{101..103}`) → HF checkpoint uploads ($S_5$, Mod-Div, 30%), `assets/stage4_generalization_controls.png`, **Review #6**, **PR #7**.
2. **Stage 5 (`~2–3 hrs`, `{101..105}`, $N=5$):** Causal ablations ($H_6$: oblique vs. $\kappa_t$, `C-Muon` norm-matched, `PE5` vs. `SVD` $H_{3a}$, `RowClip` vs. `no-clip`), Polar Express $K \in \{1,2,3,5,8\}$ frontier, pure systems `eager`/`CUDAGraph` ($H_{3b}$), Review #7, PR #8.
3. **Stages 6–7 (`~6–9 hrs`, Untouched `{0..19}`, $N=20$):** Frozen 20-seed paired confirmations (`H_min=10,000`), 10-seed $S_5$, 50k $H_2$ stress test, 2D sensitivity heatmaps, `Scion`, paired Wilcoxon + Holm–Bonferroni, HF uploads, Review #8, PR #9.
4. **Final Deliverables (`~1.5–2 hrs`):** All publication figures, X/Twitter summary, NeurIPS poster, animated grokking race GIF, deployed GitHub Pages UI (`docs/`), compiled LaTeX `reports/paper.pdf`, `README.md`, and Independent Final Audit.

## 4. Live Resource & Cost Telemetry (Sampled 2026-12-31 17:04 CET)
- **GPU Utilization:** `21%` (Stage 4 range `13%–82%` on NVIDIA RTX 5070 Laptop GPU, `55°C`, `28.8 W`)
- **GPU VRAM Usage:** `37.0%` system-wide (`3,018 / 8,151 MiB`); PyTorch training peak `< 5%` (`~0.20–0.34 GB`)
- **CPU Utilization:** `20.4%` (range `20%–57%` on AMD Ryzen 7 260)
- **System RAM Usage:** `71.2%` (`23.93 / 33.62 GB` total; training process RSS `~2.1 GB` / `~6.3%`)
- **Cloud Compute Cost:** **`$0.00`** (100% local GPU)
