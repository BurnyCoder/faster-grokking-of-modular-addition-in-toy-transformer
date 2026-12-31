# Independent Adversarial Review #5 — Stage 3 (`S3-00`..`S3-03`, 70 Runs)
**Date:** 2026-12-31  
**Verdict: HOLD BEFORE STAGE 4 / CANDIDATE B LOCK — 4 CRITICAL, 5 MAJOR, AND 5 MINOR FINDINGS IDENTIFIED & TRACKED FOR REMEDIATION**

---

## 0. Verification Passed (Independently Confirmed from Raw Disk & Code)
1. **Stage 3 File Completeness:** Exactly **70** valid JSON files exist in `results/stage3/` (`S3-00`: 12, `S3-01`: 29, `S3-02`: 5, `S3-03`: 24; **99** official JSONs across `results/stage1..3/`, 0 malformed/incomplete; `docs/data/runs_summary.json` = 99; `reports/generated/all_runs_table.md` = 99 data rows; `reports/generated/stage3_3seed_table.md` = 12 data rows).
2. **Confirmation Seed Isolation (`{0..19}`): 100% INTACT.** Verified across ALL 99 JSONs in `results/` (`seed` distribution: `{101: 75, 102: 12, 103: 12}`), 81 entries in `checkpoints/`, and 100 entries in `logs/`. **ZERO confirmation seeds `{0..19}` exist anywhere.**
3. **Config Parity Inside 3-Seed Groups:** Across all 12 groups in `STAGE3_3SEED_GROUPS`, optimizer and loss configs match identically across `{101, 102, 103}`.
4. **Unscaled Decoupled WD Implementation (`src/fastgrok/optimizers.py:676`):** `CautiousMuon.step()` literally applies `p.mul_(1.0 - lr * wd)` without multiplying `wd` by `c_scale` (so Liang et al. `2411.16085` Alg. 2 WD-scaling is absent — however, see **C2** below for the `c_scale` step-size / relative-WD confound).
5. **3-Seed Table Numbers (`AUTO:STAGE3_3SEED_TABLE`) & Side-by-Side Predictions:** Verified exact match against raw JSONs for all 12 rows (`T_s99`, `W_s99`, collapses, `N_eff`, `cfam`) and sample predictions.

---

## 1. CRITICAL FINDINGS

### C1. Substring-Match Bug in `scripts/regenerate_all.py:678` Publishes False Auto-Generated Claims in `README.md` & `stage3/experiment.md`
- `muon_hi = next(d for d in stats if "Muon (PE5, lr=0.06" in d["label"])` matched Rank 1 `"Locked Cand B: Unscaled C-Muon (PE5, lr=0.06, wd=0.50, no-clip)"` instead of Rank 7 `"Baseline: Muon (PE5, lr=0.06, wd=0.25, no-clip)"`, printing `"beating expanded-grid Muon PE5 (600 / 18.07 s) by 1.00×"` and `"Unlike Muon (N_eff = 6.7)"` (true baseline: `1,440` / `35.55 s`, `2.40×` / `1.97×`, median `N_eff = 55.9`).
- Several literals (`AngularMuown` `N_eff=1.9–4.7` vs true `1.25–4.70`, `stock_ce_rel_grad_err` `0.32–0.36` vs true `0.258–0.359`, and `1,440`/`1,520`/`139`/`66`/`164`/`32`/`24/24`) were hardcoded inside `build_stage3_summary_markdown()`.
- **Fix:** Match strictly via `d["label"].startswith("Baseline: Muon (PE5, lr=0.06")`, compute 100% of numbers dynamically from JSON, and re-run `scripts/regenerate_all.py`.

### C2. Effective Step-Size, Frobenius-Norm, Spectral-Norm & Relative-WD Confound in `CautiousMuon` vs. Under-Screened `Muon` (`lr ≤ 0.06`)
- Direct in-memory probe of `C-Muon (lr=0.06, wd=0.50)` on Nanda 1L `seed=101` (steps `1..600`): `mask.mean() ≈ 0.55–0.60` → `c_scale ≈ 1.66×–1.98×` → effective aligned coord LR `0.095–0.127`, Frobenius step norm **`1.38×–1.43×`** (`2.06×` step 1), and **spectral norm `||upd||_2 / ||u||_2` inflated `2.51×–7.40×`** (breaking semi-orthogonality, which mechanistically explains `N_eff = 6.7` vs `55.9`!).
- Plain `Muon (PE5)` was never tested above `lr = 0.06`, and `C-Muon (wd=0.50)` has the same `update_norm / decay` ratio as `Muon (wd ≈ 0.35)`.
- **Fix:** Run `Muon (PE5)` at `lr ∈ {0.08, 0.10, 0.12}` × `wd ∈ {0.25, 0.35, 0.50}` (+ `Muon lr=0.06, wd=0.50` on `s102/s103`) on `{101, 102, 103}` before locking Candidate B, and add Frobenius-matched `C-Muon` (`c_scale = ||u||_F / ||u*mask||_F`) and unrescaled `C-Muon` (`c_scale = 1.0`) ablations in Stage 5.

### C3. Evaluation Bug Invalidates Track 1B `Harmonic Loss` Negative Results (`src/fastgrok/trainer.py` & `metrics.py`)
- `harmonic_loss` (Baek et al., 2025, `arXiv:2502.01628`) trains Euclidean-distance logits `-n * log(||w_c - h||_2)` (`argmin_c ||w_c - h||_2`), yet `_evaluate()`, `drop_latch`, `sample_predictions()`, and `compute_fourier_diagnostics()` used dot-product `model(x).argmax(-1)`.
- Raw JSON `S3-02_track1b_cmuon_harmonic_n1_s101.json` had `family_power_share = 91.17%` (`N_eff = 1.99`) while reporting `12.36%` test acc; direct probe at step 500 showed true Euclidean `argmin` = `70.03%` train / `68.98%` test vs wrong dot-product `40.16%` / `41.90%`!
- **Fix:** Add loss-consistent prediction logits helper (`compute_prediction_logits`) used across `_evaluate`, `drop_latch`, `sample_predictions`, and `compute_fourier_diagnostics`; add unit test; re-run `S3-02_track1b_cmuon_harmonic_n1/n2`.

### C4. Asymmetric Candidate B Pool & Boundary-Truncated / Cliff-Strawman Baselines (`AngularMuown`, `SOAP`, `AdamW`, `Muon`)
- `AngularMuown` tied `C-Muon` on median (`810`) and beat it on mean (`936.7` vs `1,026.7`) at matched `wd=0.25`, yet was never tested at `wd=0.50, aux_wd=1.0`.
- `SOAP (lr=3e-3)` improved monotonically across `wd = 0.5 → 1.0 → 3.0` (`5,700 → 3,000 → 1,200`) and stopped at the boundary (`wd=5.0`, `lr=6e-3` untested).
- `AdamW` & `AdamW + RowClip` were only screened at `lr=3e-3, wd=3.0` (which oscillated on `s102/s103`) and `lr=1e-3` (`DNF`), never at `lr=3e-3, wd=2.0` or `lr=2e-3, wd=2.0/3.0`.
- **Fix:** Execute targeted Stage 3b closure patch covering all four families on `{101, 102, 103}` (`{0..19}` strictly untouched!) before locking Candidate B and advancing to Stage 4.

---

## 2. MAJOR FINDINGS
- **M1 (`assets/stage3_selection_gate.png`):** Truncated y-axis (`15..109`) & `s101`-only cherry-picking + 3 crossing leader lines in Panel B; unmatched lr/polar/clip curves & unmarked early termination in Panel C; Rank 9/10 reversed & unpaired black dots in Panel A; dead `s3_grok` code.
- **M2 (Preregistration Rev. 3 Drift & `RowClip` Pruning):** 31/70 Stage 3 runs used cells outside Rev. 3 (`Go-MUON lr=0.04/0.06`, `SOAP/EGD/Lion/Grokfast wd=3.0`, `Muon/C-Muon/AngularMuown lr=0.04`, `OrthoGrad lr=0.1`); `C-Muon (wd=0.50) + RowClip` was only tested on `s101` (need `s102/s103`). Commit a transparent **Rev. 4 Pre-Confirmation Amendment** to `reports/preregistration.md` before touching `{0..19}`.
- **M3 (CUDA Non-Determinism on `stock_ce` Repeat):** Identical `S2-02` vs `S3-00` `Go-MUON Exact SVD + stock CE` diverged by step 10 (`T_s99 = 510` vs `DNF`, `min=99.09%` vs `98.51%`) because `torch.use_deterministic_algorithms` is not set. Disclose explicitly.
- **M4 (Prose Numerical Errors):** `stage3/learnings.md` listed `6` instead of `8` `Go-MUON` configs, `1,030–1,900` instead of `1,030–2,400`, missed `<99%` ripples on 2/8 `s101` configs, understated `C-Muon N_eff` (`5.0–7.2` vs `5.01–8.41`), understated `AngularMuown N_eff` (`1.9–4.7` vs `1.25–4.70`), overstated `Muon` density (`50–56` vs `23.80` on `s102`), conflated Janati's published `5,400` median with our `6,600` `s101` run, omitted `Cand B`'s `2.09%` median common-mode power, and wrote `24/24` without clarifying `30/30` including parity controls.
- **M5 (Coupled `wd`/`aux_wd` & Variable Final Step):** `C-Muon wd=0.50` raised `aux_wd` `0.8 → 1.0`; clarify final mechanistic metrics are evaluated at `T_s99 + H_min` (or `15,000` if DNF).

---

## 3. MINOR FINDINGS
- **m1:** Stale `reports/progress.md`, `reports/experiments/experiments.md` Stage 3 index row, `reports/plan.md`, `reports/runs.md` VRAM/RAM/time (`0.34 GB / 2.12 GB`, `341.0 min`), and `README.md` `28/28` vs `29/29` test count.
- **m2:** `README.md` Candidate B prose still mentions `+ RowClip` / `NorMuon + OrthoGrad`.
- **m3:** List `S3-00 (12), S3-01 (29), S3-02 (5), S3-03 (24)` cleanly in `reports/runs.md`.
- **m4:** Remove dead `s3_grok` list in `scripts/regenerate_all.py`.
- **m5:** Explain `Cand B`'s benign `~2.1%` common-mode power vs Softmax Collapse's `90.2%–91.8%`.
