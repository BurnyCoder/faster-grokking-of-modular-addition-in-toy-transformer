# Live Project Progress Report (`reports/progress.md`)

**Timestamp:** 2026-12-31 10:35 CET  
**Overall Plan Completion:** **~48% Done / ~52% Remaining** (`174` official screening runs completed across Stages 1–4 on `{101, 102, 103}`; `11` checkpoints live in Hugging Face Collection; Independent Adversarial Reviews #1–#5 passed; `30/30` pytest tests green; confirmation seeds **`{0..19}` remain 100% untouched**).

---

## 1. What Is Done
- **Phase 0 (Reviews & Preregistration — PR #1 merged):** Full-text review of 23 papers + 9 repos (`reports/{literature,state-of-the-art,standardized-methods}-review.md`), pre-registration (`reports/preregistration.md`, Rev. 2–4), Independent Adversarial Review #1.
- **Phase 1 (Modular Codebase & Code/Math Audit — PRs #2–#3 merged):** `src/fastgrok/`, live dashboard (`http://127.0.0.1:8777`), `scripts/regenerate_all.py`, Independent Adversarial Review #2, `30/30` passing pytest tests.
- **Stage 1 (`S1-01`, `1` run — PR #4 merged):** Single-seed Candidate A pilot on Nanda 1L `p=113` (`T_s95=610`, `T_f99=1,460`, `0` collapses) + Review #3.
- **Stage 2 (`S2-01..03`, `28` runs — PR #5 merged):** Random-label anti-leakage PASSED (`1.09%`), causal $H_2$ proof on `Muon` (`172` collapse eval steps cured to `0`, `probe = 99.37%`), `26` symmetric Rev. 3 baselines & controls on `s101` + Review #4.
- **Stage 3/3b/3c (`S3-00..05`, `101` runs — PR #6 merged):** Complete 3-seed `{101, 102, 103}` selection gate on Nanda 1L `p=113` (`30%`, full-batch) + Review #5 closure + 6 additional HF uploads (`11` total live):
  - **Locked Candidate B Champion (`AngularMuown PE5, lr=0.10, wd=0.50, no-clip + log1p-CE`):** median **`T_s99 = 450`** (`460 / 450 / 400`, `W_s99 = 14.29 s`, `0/3` collapses, `N_eff = 2.61`, `cfam = 98.86%`) — **`2.64×`** faster in steps & **`2.24×`** faster in wall-clock than fastest single baseline `Muon PE5 (lr=0.10, wd=0.50)` (`1,190` / `31.99 s`), **`2.67×` / `4.61×`** vs. Goldilocks `SOAP (wd=3.0)` (`1,200` / `65.88 s`), **`6.22×` / `2.52×`** vs. stable `AdamW+RowClip (wd=2.0)` (`2,800` / `36.03 s`).
  - **Paired `fp64`-CE parity** exact (`2,200` vs. `2,200`); **paired common-mode proof** showed `>6,635×` reduction (`91.8%` → `0.014%`); **fixed Euclidean `Harmonic (n=2)`** hit `T_f99 = 430` (`5` late dips, `T_s99 = DNF`).
- **Stage 4a (`S4-01A`, `33` runs — pushed on `stage-4-power2l-s5-and-track2`):** Symmetric `seed=101` Goldilocks screening on co-primary **Power 2L `p=97` (`50% BS=512`, Track 1A `init_norm=None`, `row_clip_1d=False`, uniform `6k+5k`)**:
  - **Positive Result — Algorithmic Step Record:** Locked **Candidate A (`Go-MUON PE5, K=4, lr=0.04, wd=0.25, aux=1e-3 + RowClip c=1.75`)** hit **`T_f99 = T_s99 = 150` steps (`15` epochs, `30`-step delay!)**, `W_s99 = 24.01 s`, `0` collapses — **`4.0×`** faster than fastest plain `Muon` (`600`) and **`3.8×`** faster than `cliptogrok`'s published Track 2 `570`-step (95%) record without sphere init! (Paired no-clip `Go-MUON` had one 0.08 pp dip at step `1,760` → `1,770`; `{102, 103}` running now.)
  - **Positive Result — Wall-Clock Record:** Locked **Candidate B (`AngularMuown PE5, lr=0.06, wd=0.10, aux=1e-3, no-clip`)** hit **`T_s99 = 260` (`11.26 s`) on `s101`** and **`250` (`11.56 s`) on `s102`** (`0` dips, `0` collapses, `cfam = 98.1%`) — **`2.3×–3.2×`** faster in steps & **`1.9×–2.8×`** faster in wall-clock than plain `Muon` (`600 / 800`, `21.58 s / 32.12 s`) and **`>13×`** faster than Track 1A `Lion+RowClip` (`3,500` / `DNF`).
  - **Negative Results:** All `8/8` no-clip `AdamW` configs (`lr ∈ {3e-4..3e-3} × wd ∈ {0.1..3.0}`), `AdamW+RowClip`, `Grokfast-EMA`, and high-LR `SOAP (lr=3e-3)` either failed to cross 99% within 6k steps or suffered periodic minibatch slingshot collapses (`4–105` collapse steps → `T_s99 = DNF`, `probe = 97.7%`). Direct transfer of `AngularMuown (aux_lr=4e-3)` collapsed (`102` collapses, `probe = 99.96%`), cured completely by calm Pre-LN `aux_lr=1e-3`.

## 2. What Is Running Right Now
- **Active GPU Task (`stage4b1_power_50_gate` → `stage4d_nanda_track2_and_randortho`):**
  - Completed `11 / 20` runs of `stage4b1` (`s101` lower-WD/LR `AdamW` & `Muon` boundary checks + first half of `{102, 103}` 3-seed gate); currently running `[12/20]` (`Cand A Go-MUON + RowClip c=1.75`, `seed=102`).
  - Queued automatically right after `stage4b1`: **`stage4d_nanda_track2_and_randortho`** (`16` Nanda 1L runs: matched Track 2B `1/16` embed init + normalized readout across 5 optimizers on `{101, 102, 103}` + `random_ortho` negative control).
  - **Estimated Time for Active Batch:** `~75–90 min` remaining; next check-in scheduled in `~27 min`.

## 3. What Is Not Done Yet / Planned (~52% Remaining, ~15–20 hrs Local GPU + Synthesis)
1. **Stage 4b2, 4c, 4d-Power (`~5–6 hrs`):** Power 2L `p=97` **30% `BS=512`** & strictly separated **50% full-batch** 3-seed gates; non-commutative **$S_5$ permutation composition (`BS=960`)** & **modular division $\bmod 97$** ($H_5$) + Track 2 rigid **Spherical** $S_5$ negative control; Track 2A matched `project_to_sphere` on Power 2L; HF checkpoint uploads, Review #6, PR #7.
2. **Stage 5 (`~2–3 hrs`, `{101..105}`, $N=5$):** Causal component ablations ($H_6$: `AngularMuown` oblique vs. $\kappa_t$ decay, `C-Muon` Frobenius-matched vs. unrescaled, `Go-MUON` `PE5` vs. `SVD` $H_{3a}$ & `RowClip` vs. `no-clip`), Polar Express $K \in \{1, 2, 3, 5, 8\}$ frontier, pure systems `eager_reference` vs. `gpu_resident` vs. `CUDAGraph` ($H_{3b}$), Review #7, PR #8.
3. **Stages 6–7 (`~6–9 hrs`, Untouched Confirmation Seeds `{0..19}`, $N=20$):** Paired 20-seed confirmatory sweeps (`25k + 10k`, mandatory `H_min = 10,000`) on Nanda 1L `p=113` (30%), Power 2L `p=97` (`50%` & `30% BS=512` + `50%` full-batch), 10-seed $S_5$ (`50k + 10k`), 50k-step $H_2$ long-horizon stress test, 2D $(\eta, \lambda)$ & split-fraction sensitivity heatmaps, `Scion` check, full paired statistics (Wilcoxon, bootstrap 95% CI, Holm–Bonferroni), HF uploads, Review #8, PR #9.
4. **Final Deliverables (`~1.5–2 hrs`):** All final figures, X/Twitter 1-image summary, NeurIPS poster, animated grokking race GIF, deployed GitHub Pages interactive UI (`docs/`), compiled LaTeX `reports/paper.pdf`, `reports/summary.md`, `README.md`, and Independent Final Scientific Audit.

## 4. Live Resource & Cost Telemetry (Sampled 2026-12-31 10:33 CET)
- **GPU Utilization:** `53%` (observed range `14%–53%` across elementwise/spectral/K-FAC ops on NVIDIA RTX 5070 Laptop GPU, `56°C`, `27.8 W`)
- **GPU VRAM Usage:** `30.2%` system-wide (`2,464 / 8,151 MiB`); PyTorch training peak `< 5%` (`~0.34–0.38 GB`)
- **CPU Utilization:** `51.6%` (range `23%–52%` on AMD Ryzen 7 260)
- **System RAM Usage:** `73.8%` (`24.81 / 33.62 GB` total; training process RSS `~2.1 GB` / `~6.3%`)
- **Cloud Compute Cost:** **`\$0.00`** (100% local GPU)
