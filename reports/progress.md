# Live Project Progress Report (`reports/progress.md`)

**Timestamp:** 2026-12-31 19:26 CET (Paused Cleanly for Next Session)  
**Overall Plan Completion:** **~62% Done / ~38% Remaining** (`269` official screening runs completed across Stages 1–4 on `{101, 102, 103}`; **`20` checkpoints live in Hugging Face Collection**; Independent Adversarial Reviews #1–#5 passed; `30/30` pytest tests green; confirmation seeds **`{0..19}` remain 100% untouched**; all active training postponed cleanly).

---

## 1. What Is Done
- **Phase 0 & 1 (PRs #1–#3 merged):** Full-text review of 23 papers + 9 repos, Pre-registration (Rev. 2–4), Reviews #1–#2, modular GPU-resident `src/fastgrok/`, live dashboard (`http://127.0.0.1:8777`), `scripts/regenerate_all.py`, `30/30` pytest tests passing.
- **Stages 1–3 (`130` runs on Nanda 1L `p=113` 30% full-batch — PRs #4–#6 merged, `11` HF checkpoints):**
  - **Locked `Cand B [Ours]` (`AngularMuown+PE5+log1p-CE`):** median **`450` steps** (`460 / 450 / 400`, `14.29 s`, `0/3` col, `N_eff = 2.61`, `cfam = 98.9%`) — **`2.64×`** faster in steps & **`2.24×`** faster in wall-clock than `Muon PE5 [Prior]` (`1,190` / `31.99 s`), **`2.67×` / `4.61×`** vs. `SOAP [Prior]` (`1,200` / `65.88 s`), **`6.22×` / `2.52×`** vs. stable `AdamW+RowClip [Prior]` (`2,800` / `36.03 s`).
  - `fp64`-CE parity exact (`2,200` vs. `2,200`); paired common-mode collapse proof (`>6,635×` reduction: `91.8%` → `0.014%`); Reviews #3–#5 passed.
- **Stage 4 Completed Sub-Stages (`139 / 162` runs done; `9` Stage 4 HF checkpoints live — `20` total; full report in [`reports/experiments/stage4/experiment.md`](experiments/stage4/experiment.md)):**
  - **`stage4a` (`33/33`) + `stage4b1` (`20/20`) — Power 2L `p=97` (`50% BS=512`, `n=3`, Track 1A `init_norm=None`):**
    - **`Cand A [Ours]` (`Go-MUON+PE5+RowClip c=1.75`):** `150 / 680 / 160` → **median `160` steps** (`24.01 s`, `0/3` col; **`4.06×`** vs. `Muon PE5 [Prior]` at `650`, **`11.06×`** vs. paired no-clip `Go-MUON` at `1,770 / DNF / 160`, `1/3` col).
    - **`Cand B [Ours]` (`AngularMuown+PE5`):** `260 / 250 / 280` → **median `260` steps** (`T_f99 == T_s99`, **`11.56 s`**, `0/3` col; **`2.50×`** faster in steps & **`2.09×`** faster in wall-clock than `Muon PE5 [Prior]`).
    - Negative: `8/8` `AdamW [Prior]` configs DNF/slingshot; Track 1A `Lion+RowClip [Prior]` = `3,500` median.
  - **`stage4d-Nanda` (`16/16`) — `random_ortho` Control & Track 2B (`1/16` + NormReadout, Nanda 1L `p=113`, `n=3`):**
    - `random_ortho` PASSED (`T_tr99 = None`, `DNF`).
    - Matched Track 2B **`Muon PE5 [Prior]`** hit **`60 / 60 / 60` steps (`1.69 s` med, `0/3` col)** (`3.17×` faster than Hampton `AdamW wd=0 [Prior]` at `190` / `2.43 s`); **`Unscaled C-Muon [Ours]`** hit `90` (`2.82 s`, `0/3` col); `AdamW wd=1` & `AngularMuown wd=0.5/aux_wd=1` collapsed (`DNF`) under unit-norm readout + high WD.
  - **`stage4d-Power` (`18/18`) — Track 2A (`project_to_sphere 1.75`, Power 2L `p=97`, `n=3`):**
    - Verbatim `Clip to Grok [Prior]` reproduced (`T_f99 = 500 / 470 / 600`, `T_s99 = DNF / 470 / DNF`); matched **`Cand A [Ours]`** hit **`190 / 190 / 190` steps (`17.93 s`, `0/3` col)**; inflating weights to `1.75` hurt no-clip `AngularMuown` (`1,030`) & `Muon` (`3,550`).
  - **`stage4c` (`39/39` COMPLETE!) — Non-Commutative $H_5$ Controls:**
    - **Mod-Div $\bmod 97$ (`18/18`):** **`Cand A [Ours]`** = **`190` med** (`170 / 1,650 / 190`, `16.82 s`, `0/3` col, `4.00×` vs `Muon`); **`Cand B [Ours]`** = **`380` med** (`370 / 380 / 380`, `16.86 s`, `0/3` col, `2.00×` vs `Muon` `760`, `15.8×` vs `Lion+Clip` `6,000`, `AdamW` `3/3` collapsed); `Unscaled C-Muon [Ours]` fragile (`500 / DNF / DNF`).
    - **Non-Abelian $S_5$ (`21/21`):** **`Cand A [Ours]`** = **`400` med** (`340 / 1,270 / 400`, `36.48 s` med, `0/3` col, **`5.62×`** vs `Muon [Prior]` `2,250` med, **`3.37×`** vs published `Clip to Grok` `1,348`); **`Cand B [Ours]`** = **`550` med** (`580 / 430 / 550`, `T_f99 == T_s99` on all 3 seeds, **`25.84 s` med**, `0/3` col, **`4.09×` steps / `3.10×` wall-clock** vs `Muon [Prior]` `2,250` / `80.06 s`, **`18.5×`** vs Track 1A `Lion+RowClip c=1.0` `10,150`); `Unscaled C-Muon [Ours]` = `1,850` med (`0/3` col); **Rigid Spherical Control (`Yildirim 2603.05228`)** = **`3,350 / DNF / DNF` → median `DNF`** (`2/3` failed).
  - **`stage4b2` (`13/36` done — Paused Cleanly):** On harder Power 2L `30% BS=512` (`s101/s102`), **`Cand B [Ours]` (`AngularMuown+PE5`)** achieved **`1,520 / 1,130`** (`67.53 s / 46.22 s`, `0/2` col, `s101` uploaded to HF), **`Cand A [Ours]`** achieved `5,150 / 4,100` (`T_f99 = 480 / 440`, `4 / 0` col, `s101` uploaded to HF), while `Muon PE5 [Prior]` hit `4,950 / DNF`, `Lion+Clip [Prior]` hit `9,100 / DNF`, `Unscaled C-Muon [Ours]` hit `DNF / DNF` (`0 / 1` col), and `AdamW [Prior]` collapsed `3/3` (`21` collapse steps).

## 2. What Is Running Right Now
- **NONE (All Training Postponed Cleanly for Next Session):** Zero background training jobs or timers active. Resume seamlessly from run `[14/36]` via `.venv\Scripts\python.exe -u scripts/run_stage.py --stage stage4b2_power_30_and_fullbatch`.

## 3. What Is Not Done Yet / Planned (~38% Remaining, ~10–14 hrs Local GPU + Synthesis)
1. **Finish Stage 4 (`~1 hr`):** Run remaining `23/36` `stage4b2` runs (`s103` `30% BS=512` + `18` `50%` full-batch) → regenerate `assets/stage4_generalization_controls.png` + run **Independent Adversarial Review #6**.
2. **Stage 5 (`~2–3 hrs`, `{101..105}`, $N=5$):** Causal ablations ($H_6$: oblique vs. $\kappa_t$, `C-Muon` Frobenius-matched vs. unrescaled, `PE5` vs. `SVD` $H_{3a}$, `RowClip` vs. `no-clip`), Polar Express $K \in \{1,2,3,5,8\}$ frontier, pure systems `eager`/`CUDAGraph` ($H_{3b}$), Review #7.
3. **Stages 6–7 (`~6–9 hrs`, Untouched `{0..19}`, $N=20$):** Freeze configs in Git before touching `{0..19}`; run 20-seed paired confirmations (`H_min=10,000`), 10-seed $S_5$, 50k $H_2$ stress test, 2D sensitivity heatmaps, `Scion`, paired Wilcoxon + Holm–Bonferroni, HF uploads, Review #8.
4. **Final Deliverables (`~1.5–2 hrs`):** All publication figures, X/Twitter summary, NeurIPS poster, animated grokking race GIF, deployed GitHub Pages UI (`docs/`), compiled LaTeX `reports/paper.pdf`, `README.md`, and Independent Final Audit.

## 4. Last Recorded Resource & Cost Telemetry (RTX 5070, 2026-12-31 18:39 CET)
- **GPU Utilization (during active training):** `17%–82%` (`55°C`, `27–29 W`); currently idle (`0%`)
- **GPU VRAM Usage (during active training):** `27%–37%` system-wide (`2.8–3.0 / 8.15 GB`); PyTorch training peak `< 5%` (`0.32–0.34 GB`)
- **CPU Utilization:** `0%–57%` on AMD Ryzen 7 260
- **System RAM Usage:** `62%–80%` (`~23.5–24.0 / 31.31 GB`; training process RSS `~2.1 GB`)
- **Total Cloud Compute Cost:** **`$0.00`** (100% local GPU)
