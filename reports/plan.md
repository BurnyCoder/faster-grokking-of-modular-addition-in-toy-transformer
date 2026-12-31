# Master Research & Engineering Plan (`reports/plan.md`)

**Date:** 2026-12-30  
**Goal:** Reproduce the true current empirical state-of-the-art fast-grokking implementations for modular addition in toy Transformers and surpass them in both **sustained optimization steps ($T_{\text{sustained}}^{99}$)** and **CUDA-synchronized GPU wall-clock time ($W_{\text{sustained}}^{99}$)** while maintaining zero post-grokking collapse and generalizing to non-commutative controls ($S_5$, modular division $\bmod 97$).

## Phased Execution Architecture

1. **Phase 0 — Literature, SoTA, Standardized Methods & Preregistration (Complete)**
   - Completed full-text reads of 23 papers + 9 upstream repos + PyTorch/NeMo libraries (`reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/standardized-methods-review.md`).
   - Pushed `reports/preregistration.md`, `reports/runs.md`, `reports/progress.md`, initial `README.md`, initialized `uv` + GitHub repo `BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer` BEFORE any results existed.
   - Completed independent NeurIPS-style Adversarial Review #1 (`reports/reviews/review_01_preregistration.md`) and merged PR #1 resolving all 7 critical blocking findings ($N=20$ paired confirmation seeds `{0..19}`, locked $M=6$ Holm–Bonferroni family, strictly disjoint screening seeds `{101..105}`, $H_{\min}=10{,}000$ no-truncation horizon, orbit-safe Fourier metrics, TF32 disabled).
2. **Phase 1 — Modular TDD Core Package, Live Dashboard & Review Gate #2 (Complete)**
   - Built `src/fastgrok/` (reusing `NVIDIA-NeMo/Emerging-Optimizers`, `lion-pytorch`, and cleanly vendored upstream `grokfast.py`, `orthograd.py`, `norms.py`, `egd.py`) + faithful `Go-MUON` (Che 2026) with Polar Express + `log1p`-CE + orbit-safe mechanistic metrics + GPU-resident/`CUDAGraph` trainer + real-time dashboard (`src/fastgrok/dashboard_server.py`, `ui/live_dashboard.html`).
   - Completed independent Adversarial Review #2 (`reports/reviews/review_02_code_math.md`) catching and resolving 10 critical code/math/systems/security bugs + 8 major improvements, verified by a 30-test TDD + regression suite (`uv run pytest -v`, including Reviews #4–#5 regressions).
3. **Phase 2 — Staged Experimental Execution & Continuous Publishing (In Progress ~60% Done — Stages 1–3 Complete; Stage 4 `126` Runs Complete across Power 2L 50%, Track 2A/2B, Mod-Div `18/18`, & $S_5$ `21/21`; `stage4b2` Running Now)**
   - Strictly follow staged rollout (Stage 1 single-seed Candidate A `seed=101` $\to$ Stage 2 fast baselines/controls `<1h` on `{101..103}` $\to$ Stage 3 Candidate B selection & Track 1B $\to$ Stage 4 Power 2L $p=97$ + $S_5$/mod-div controls + Track 2 $\to$ Stage 5 causal ablations & wall-clock frontier on `{101..105}` $\to$ Stage 6 20-seed paired confirmation on `{0..19}` & 2D Goldilocks sweeps $\to$ Stage 7 alternative methods).
   - After every model train and eval: update `results/`, `reports/experiments/`, `reports/progress.md`, `reports/runs.md`, `README.md`, push to GitHub, upload checkpoints + example outputs to Hugging Face Collection (`BurnyCoder`), and run per-stage adversarial reviews in `reports/reviews/`.
4. **Phase 3 — Automated Regeneration, Paper, GitHub Pages UI & Final Independent Audit**
   - Run `scripts/regenerate_all.py` to generate all tables, LaTeX macros, publication figures, X/Twitter diagram, NeurIPS poster, animated grokking race GIF, and GitHub Pages JSON directly from `results/` (zero hand-typed numbers).
   - Compile `paper/main.tex` $\to$ `reports/paper.pdf` (Libor "Burny" Burian, Hypercurious Lab, `burian.lib@gmail.com`, `2026-12-30`, AI statement at bottom of paper only).
   - Deploy interactive UI to GitHub Pages (`docs/`), verify visually, complete `reports/summary.md`, `docs/`, and independent Final Audit (`reports/reviews/review_final_audit.md`).
