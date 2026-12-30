# Adversarial Review #1: Pre-Registration, Literature Synthesis & Experimental Design Audit

**Target Artifact:** `reports/reviews/review_01_preregistration.md`  
**Reviewed Documents:** `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/standardized-methods-review.md`, `reports/preregistration.md`, `reports/runs.md`, `README.md`  
**Cross-Checked Sources:** Full texts of 22 arXiv papers + `cliptogrok.pdf`  
**Reviewer Role:** Independent NeurIPS Reviewer & Methodological Auditor  
**Date:** 2026-12-30

---

## Overall Verdict: **MAJOR REVISION (BLOCKING — RESOLVED PRIOR TO CODING)**

The literature synthesis is unusually broad and up to date, and the research thesis—uniting curvature/spectral updates, numerical CE accuracy, norm control, and GPU-resident execution while auditing post-grok stability and $S_5$ generality—is scientifically compelling. However, the initial pre-registration and run matrix contained **7 critical blocking flaws** and **11 minor factual/citation discrepancies** that had to be fixed before coding.

---

## 1. Critical Blocking Issues Identified & Resolutions

### C1. Zero Statistical Power at $N=10$ Under 48 Holm–Bonferroni Contrasts
- **Finding:** Exact two-sided Wilcoxon signed-rank minimum $p$-value at $N=10$ is $2/2^{10} = 0.001953$, which cannot beat $\alpha / 48 = 0.00104$; Fisher's exact test at $N=10$ also lacks power (`0/10` vs `4/10` yields $p = 0.0867$).
- **Resolution Applied:** Upgraded confirmatory paired seeds to **$N = 20$ (`seeds 0..19`)** ($p_{\min} = 1.9 \times 10^{-6}$; Fisher's exact `0/20` vs `5/20` gives $p = 0.047$) and explicitly locked the **primary Holm–Bonferroni family to $M = 6$ contrasts** (single locked Candidate A vs. single fastest screening-selected baseline, and single locked Candidate B vs. that same fastest baseline across the 3 primary regimes: `Nanda 1L p=113 30%`, `Power 2L p=97 50% BS=512`, `Power 2L p=97 30%`). All other pairwise comparisons are explicitly marked secondary/exploratory.

### C2. Seed Leakage (`seed=0` in Stages 1–5) & Missing Goldilocks Screening Grids
- **Finding:** `runs.md` ran Stages 1–3 on `seed=0` despite `preregistration.md` reserving `{0..9}` for confirmation, and omitted explicit screening grids and selection rules.
- **Resolution Applied:** Moved **all** pilots, Goldilocks $(\eta, \lambda/c)$ screening sweeps, candidate selection, and Stage 5 ablations strictly onto disjoint **screening seeds `{101, 102, 103}`** (and `{101..105}` for Stage 5 ablations). Confirmation seeds `{0..19}` remain 100% untouched until every hyperparameter and candidate definition is frozen in Git. Added explicit per-optimizer screening grids and deterministic selection rules to `reports/preregistration.md` and `reports/runs.md`.

### C3. Post-Crossing Stability Horizon Misses Known Collapses & Truncation Loophole
- **Finding:** `min(budget, max(2t, t+2000))` missed Go-MUON's step-4,470 collapse (`2608.09763` §5.2) and allowed late crossings near budget to escape verification; eval cadence was unspecified.
- **Resolution Applied:** Set total run budget = `search_budget + H_min` with **$H_{\min} = 10{,}000$** mandatory post-crossing verification steps (zero truncation loophole; only crossings $t \le \text{search\_budget}$ qualify as $T_{\text{sustained}}^{99}$), PLUS a 30k–100k $H_2$ stress test on 5 seeds for winning candidates vs. stock-CE baselines. Locked evaluation cadence to **every 10 steps for $t \le 2{,}000$ and every 50 steps thereafter**, plus an **every-step training-accuracy drop trigger** (if train acc $< 99.0\%$ post-memorization, immediately evaluate test acc).

### C4. Hypothesis $H_4$ Contradicted by Distributed Fourier Spectra of Muon/Go-MUON
- **Finding:** Fixed top-5 DFT restricted loss fails on Muon/Go-MUON because solved Muon spreads across 21–55 effective addition-family pairs (`2607.20512`, `2608.07436`).
- **Resolution Applied:** Replaced fixed top-5 restricted loss in $H_4$ and `standardized-methods-review.md` with **orbit-safe $(k,k)$ addition-family non-constant power share**, **adaptive $K_{95}$**, **prefix restricted/excluded loss at $K \in \{5, 10, 20\}$**, and explicitly disambiguated **IPR concentration** ($\sum q_i^2$) vs. **effective mode count** ($N_{\text{eff}} = 1 / \sum q_i^2$).

### C5. Initialization-Scale Confounding (`project_to_sphere` in Track 1A)
- **Finding:** Applying `cliptogrok`'s `project_to_sphere(c)` inside Track 1A violates identical-$W_0$ fairness (`init_norm` alone drives a $2.35\times$ speedup in `cliptogrok` Table 1 and flips plain AdamW from 0/10 to 10/10 in `2611.03156`).
- **Resolution Applied:** Strictly enforced **`init_norm=None`** (post-step clipping ONLY; exact identical $W_0$ across every method) throughout **Track 1A**. Moved `project_to_sphere(c)` and `1/16` embedding scaling strictly into **Track 2**, where every baseline receives the exact same matched initialization.

### C6. Candidate Proliferation & Missing `Go-MUON (Exact SVD) + log1p-CE` Baseline
- **Finding:** Candidate A silently added `OrthoGrad interface` in `runs.md`, Candidate B branched into 5 methods, and `S2-03` gave vanilla Go-MUON stock CE while giving other baselines `log1p`-CE.
- **Resolution Applied:** Locked single exact definitions for **Candidate A** (`Go-MUON [Polar Express 5, K=4, float64 OAS] + log1p-CE + Per-Row L2 Clip [init_norm=None]`) and **Candidate B** (single winner selected on `{101, 102, 103}` from the curvature-free spectral pool `{Muon, NorMuon, MuonHyperball, AngularMuown, C-Muon} + RowClip [init_norm=None] + log1p-CE`). Added mandatory baselines: **`Go-MUON (Exact SVD) + log1p-CE`**, **`Go-MUON (Polar Express 5) + log1p-CE` (no clip)**, **`AdamW + RowClip (init_norm=None)`**, **`Lion (no-clip)`**, **`SOAP`**, **plain $\ell_2$ `GradNorm`**, and **`float64`-CE reference control**.

### C7. Mathematical & Numerical Landmines in Go-MUON, `log1p`-CE, TF32, and Timing
- **Finding:** (1) Full-batch mean-reduced gradients underflow `tr(S^2)` in `float32` OAS to `0/0 = NaN`; (2) missing Che Eq. (35) $\sqrt{\max(1, m/n)}$ scaling; (3) partial vs. compact full-SVD Frobenius grafting discrepancy when rank-deficient; (4) `log1p`-CE `-inf` autograd NaN trap; (5) Blackwell TF32 mantissa truncation; (6) batch-size step-vs-epoch confounding; (7) `S5` budget too short for AdamW.
- **Resolution Applied:**
  - Multiply backward-hook `grad_output` by $B$, compute OAS & `eigh` in **`float64`** with trace normalization $S \leftarrow S / (\operatorname{tr}(S)/d)$ prior to $\operatorname{tr}(S^2)$, include $\sqrt{\max(1, m/n)}$, and unit-test exact vs. partial polar grafting.
  - Implement Barron et al. (`2610.31642`) exact non-target gather `softplus(logsumexp_{j!=y}(z_j - z_y))` (zero `-inf` masking), disable TF32 (`allow_tf32 = False`), and verify $|\mathbf{1}^\top g| < 10^{-6}$ up to margin $m=80$.
  - Run all headline wall-clock comparisons on the same GPU-resident harness excluding eval overhead (`H3b` isolates systems speedups separately); separate BS=512 vs. full-batch tables (reporting steps, epochs, and FLOPs); lock AdamW $\beta_2=0.98$, exact Nanda 1L (bias-free 226,048) & Power 2L (422,784) specs; raise $S_5$ budget to 50,000 + 10,000 steps; ensure `R2G` uses derangements + batch-size normalization + `{a,b,=}` only.

---

## 2. Minor Factual, Citation & Equation Corrections Applied

All 11 minor factual/citation corrections from the audit have been applied across `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/standardized-methods-review.md`, `reports/preregistration.md`, `reports/runs.md`, and `README.md`:
1. Corrected `cliptogrok.pdf` §3.8 head-clipping bound (`10.0` in paper prose vs. `24.0` in README snippet; both explicitly cited).
2. Removed extraneous $+\varepsilon$ from `StableMax` paper Eq. (6) ($s(x)=1/(1-x)$ for $x<0$; noting `utils.py` adds `1e-30`).
3. Distinguished Nanda App. A MLP biases (226,688 params) vs. Janati bias-free (226,048 params) and Hampton unmasked bidirectional attention.
4. Credited Barron et al. ([arXiv:2610.31642](https://arxiv.org/abs/2610.31642)) for `softplus(logsumexp)` vs. Janati piecewise `log1p`.
5. Separated Nanda Sec. 4.2 OLS cosine fit ($4.7 \times 10^{-8}$) from Sec. 4.4 2D DFT restriction ($7.24 \times 10^{-8}$).
6. Clarified Janati et al. depth-4 $>5.7\times$ lower bound, Fix 1 start step (6,000, joint `<90%`), zero-sum window (15k–20k), and exact readout-grad error (`18.95–43.42%`).
7. Standardized spelling to `Go-MUON`, added Eq. (35) $\sqrt{\max(1,m/n)}$, and noted $A_t$ has no EMA.
8. Clarified Hampton depth 10–16 baseline crossing rate (`8/10–9/10`, `112/120` across depths 2–12, 16).
9. Clarified Polar Express SVD $2\times$ slowdown was measured on GPT-2-Small ($d=768$) on H100s, and noted Tveit abstract ("7") vs. §2.1 ("6").
10. Standardized `int(0.3 * 12769) = 3,830` train pairs and distinguished CUDA 12.8 wheel vs. CUDA 13.4 driver.
11. Added missing full citations & URLs: Liu et al. ([arXiv:2605.06152](https://arxiv.org/abs/2605.06152)), Barron et al. ([arXiv:2610.31642](https://arxiv.org/abs/2610.31642)), Vyas et al. SOAP ([arXiv:2409.11321](https://arxiv.org/abs/2409.11321)), Pethick et al. Scion ([arXiv:2502.07529](https://arxiv.org/abs/2502.07529)), Li PSGD ([arXiv:1512.04202](https://arxiv.org/abs/1512.04202)), Keskar et al. ([arXiv:1609.04836](https://arxiv.org/abs/1609.04836)), NeurIPS Checklist URL, and `torch.optim.Muon` docs URL.
