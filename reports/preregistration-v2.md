# Pre-Registration Rev. 5 (Campaign v2): Controlled Ablations, Hardware Timing, and Paired Confirmation

**Date:** 2027-01-01 (Committed and merged to GitHub **before any Campaign v2 experimental run executes**, while confirmation seeds `{0..19}` remain 100% untouched across all archived `results/`, `checkpoints/`, and `logs/`.)  
**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Repository:** `BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer`  
**Supersedes for Campaign v2:** [preregistration.md](preregistration.md) (Rev. 2–4, preserved intact as historical v1 screening provenance).  
**Review Grounding:** Directly addresses every methodological, statistical, monitoring, optimizer, and architecture finding in the [1 January 2027 Independent Review](reviews/2027-01-01-independent.md), [Methods Review](reviews/2027-01-01-methods.md), [Optimizers Review](reviews/2027-01-01-optimizers.md), [Visual Review](reviews/2027-01-01-visuals.md), and [31 December 2026 Record Verification](reviews/record-verification.md).

---

## 1. Archive Preservation & Strict v1 / v2 Separation

1. **Frozen v1 Archive:** All 269 historical screening runs (`results/stage1/`–`results/stage4/`), audit artifacts (`results/2026-12-31/`, `results/2027-01-01/`, `results/audit/`), historical logs, checkpoints, and Rev. 2–4 preregistration remain untouched.
2. **Fresh Namespace:** All Campaign v2 outputs write strictly under `results/v2/<stage>/`, `checkpoints/v2/<stage>/`, and `logs/v2/`, with fresh run IDs prefixed `V2-`.
3. **Zero Pooling:** No Campaign v2 metric, statistical test, figure, or table ever pools v1 (legacy early-stopped monitor) and v2 (corrected full-budget every-step post-update monitor) runs.

---

## 2. Disjoint Seed Blocks (Resolving Rev. 2–4 §§5–6 Ambiguity)

To eliminate the conflicting post-hoc fresh-seed rules noted in the January 1 review, Campaign v2 locks five strictly disjoint seed blocks in advance:

| Block | Seeds | Role | Contamination Rule |
|---|---|---|---|
| **v2 Screening (`S4R`)** | `{101, 102, 103}` ($N=3$) | Symmetric re-screening under the single frozen v2 monitor, missing baseline repeats, and seed-101 SVD nondeterminism diagnosis | Exploratory / development only; never used for confirmatory inference |
| **v2 Ablations & Timing (`S5`)** | `{101, 102, 103, 104, 105}` ($N=5$) | Paired single-factor causal ablations ($H_6$) and Polar Express accuracy/timing tradeoff ($H_{3a}$ / $H_{3b}$) | Determines final locked Candidate A, Candidate B (including clipping choice), and fastest baseline per benchmark |
| **v2 Confirmation (`S6`)** | `{0, 1, ..., 19}` ($N=20$) | Primary paired confirmatory inference for $H_1$, $H_2$, $H_4$, $H_5$, and unordered-pair sensitivity (`{0..9}`) | **Strictly untouched** until `reports/v2-lock-manifest.json` is committed and tagged `v2-pre-confirmation-lock` |
| **v2 Sensitivity (`S6-sens`)** | `{50, 51, 52, 53, 54}` ($N=5$) | Hyperparameter perturbation and training-fraction ($f \in \{0.25, 0.30, 0.40, 0.50\}$) sensitivity | Disjoint from `{0..19}`; reported separately |
| **v2 Post-Hoc Holdout** | `{200, 201, ..., 219}` ($N=20$) | Untouched reserve ONLY if any configuration or analysis rule changes after viewing `{0..19}` | Never opened during planned Stages 4R–6 |

---

## 3. Reference Architectures & Provenance Certification

1. **One-Layer Modular Addition (`nanda_1l`):** Bias-free causal ReLU Transformer without LayerNorm (`d_model=128, num_heads=4, num_layers=1, d_mlp=512, mlp_bias=False`, 226,048 params for $p=113$, 30% ordered split, full-batch), matching the structural specification of [Janati et al., 2026](https://arxiv.org/abs/2608.07436) (`Na00s/muon-grokking`, inspired by [Nanda et al., 2023](https://arxiv.org/abs/2301.05217)) using PyTorch SDPA with TF32 disabled.
2. **Primary Two-Layer Benchmark (`power_2l`, `power_architecture="grokfast"`):** 2-layer causal GELU decoder (`d_model=128, num_heads=4, num_layers=2, d_mlp=512`, 422,784 params for $p=97$) with the exact normalized-skip residual $h + A(h)$ (`h = LN_1(x)`) and `nn.MultiheadAttention` Xavier projection initialization matching [Lee et al., 2024 (`ironjr/grokfast`)](https://github.com/ironjr/grokfast/blob/93b2248e351d4bb9e4dda8ac32a6999b8970404b/main.py#L20-L40) and [Volchkov & Rivlin, 2026 (`NiftyliuS/cliptogrok`)](https://github.com/NiftyliuS/cliptogrok/blob/main/train.py#L20-L71).
3. **Cross-Architecture Bridges (Strictly Separate Arms):**
   - `local_preln` (`x + A(LN_1(x))`, `nn.Linear` init): 5-seed (`{0..4}`) replication bridge connecting v2 directly to the archived v1 two-layer block.
   - `openai_postln` (`LN_1(x + A(x))`, fixed sinusoidal positional encoding, matching [Power et al., 2022 (`openai/grok`)](https://github.com/openai/grok/blob/3d64b1d8c1d595dd8ebdb7771998823f1b14c7b3/grok/transformer.py#L192-L315)): 5-seed (`{0..4}`) sensitivity bridge.
4. **Cryptographic Pairing Certification:** Every v2 result JSON records `git_commit`, `git_dirty`, `software_env`, `split_indices_sha256`, and `init_weight_sha256` (computed immediately after `build_model()` before optimizer construction or step 1). The statistical analysis script (`src/fastgrok/stats.py`) raises an error if paired Track 1A arms within any seed disagree on `init_weight_sha256` or `split_indices_sha256`.
5. **Local vs. Upstream Labeling Discipline:** All Track 1A recipes keep identical $W_0$ (`init_sphere_norm=None`), post-step decoder-only `RowClip` (`row_clip_skip_pos=True, row_clip_1d=False`), and explicit provenance flags (`kfac_pre_normalize_b`, `cautious_rescale`, `angular_warmup_radial`, `angular_radial_wd`, `scale_readout_with_embeddings`). Any upstream-exact clipping replication uses `row_clip_skip_pos=False, row_clip_1d=True, init_sphere_norm=c` in Track 2 and is never conflated with Track 1A.

---

## 4. Frozen Monitoring, Clocks, Censoring & Crash Recovery

1. **Identical Monitoring Across Every Paired Arm:**
   - Full-budget execution: every non-failing run executes all `total_budget = search_budget + stability_horizon` updates (zero early stopping at verification).
   - Scheduled held-out evaluations: step 0, every 10 steps for $t \le 2{,}000$, every 50 steps for $t > 2{,}000$, exact verification step $s + H_{\min}$ when active, and final step `total_budget`.
   - Every-update full-train post-update monitor (`_training_accuracy` after each step): arms at the first training crossing $\ge 99.0\%$ and triggers an immediate held-out evaluation on the **same post-update weights** whenever post-update training accuracy falls $< 99.0\%$.
   - Ordered-split reversal hygiene: on all commutative addition runs, every evaluation records both full `test_acc` and `test_acc_no_rev` (accuracy strictly on held-out pairs `(a, b)` with $a \ne b$ whose reverse `(b, a)` is also held out).
   - Unordered-pair sensitivity: a dedicated `split_mode="unordered"` block assigns each canonical pair `{(a, b), (b, a)}` wholly to train or test (zero reversed-pair overlap).
2. **Separated Cumulative Clocks & Dual Reporting:**
   - Every run records four separate cumulative counters: `train_wall_s` (update steps only, paying one uniform CUDA sync per step for post-update monitoring across all arms), `eval_wall_s` (evaluations + post-update training monitor), `mech_wall_s` (Fourier/geometry diagnostics), and `end_to_end_wall_s` (wall clock since start). Pure zero-sync / chunk-sync systems speedups ($H_{3a}$, $H_{3b}$) are measured exclusively by the dedicated interleaved `scripts/benchmark_timing.py` harness, never inferred from monitored `train_wall_s`.
   - Every speed table reports **both** onset (`T_sustained_99`, `W_sustained_99`) and verification (`T_verified_99`, `W_verified_99`, `end_to_end_W_verified_99`), where `T_verified_99` is the first evaluation step $\ge T_{\text{sustained}}^{99} + H_{\min}$.
3. **Crash Recovery:** Periodic atomic snapshots (`checkpoint_every_steps=1000`, `checkpoint_every_minutes=10.0`) write to temporary files with `os.replace()` into `*.resume.{pt,opt.pt,meta.json}` preserving exact model, optimizer (`float64` `B_bar`, Grokfast EMA), CPU/CUDA RNG, minibatch permutation/cursor, evaluation/diagnostic histories, and all four clocks.
4. **Calibrated Full-Horizon Budgets (Keeping Full $H_{\min} = 10{,}000$ Everywhere in Stages 5–6):**
   - Stage 4R Screening (`{101..103}`): Nanda 1L `10,000 + 5,000`; Power 2L 50% `6,000 + 5,000`; Power 2L 30% `10,000 + 5,000`; `S5` `15,000 + 5,000`; `mod_div` `10,000 + 5,000`.
   - Stage 5 Ablations (`{101..105}`): Nanda 1L `10,000 + 10,000`; Power 2L 50% `6,000 + 10,000`.
   - Stage 6 Confirmation (`{0..19}`): Nanda 1L `15,000 + 10,000` (plus 5-seed `50,000`-step $H_2$ stress test); Power 2L 50% BS=512 & FB `8,000 + 10,000`; Power 2L 30% BS=512 `15,000 + 10,000`; `S5` (`{0..9}`) `25,000 + 10,000`; `mod_div` (`{0..9}`) `10,000 + 10,000`.

---

## 5. Pre-Specified Hypotheses, Estimands & Statistical Analysis Plan (`src/fastgrok/stats.py`)

### Deterministic Selection & Pre-Confirmation Lock Rule (Post-Stage 5, Pre-Stage 6)
Before opening `{0..19}`, on `{101..103}` (Stage 4R) and `{101..105}` (Stage 5), we select deterministically:
- **Candidate A (Locked):** Best `Go-MUON` configuration (`RowClip` kept iff Stage 5 matched-WD ablation on `{101..105}` improves or preserves median $T_{\text{sustained}}^{99}$ with no increase in collapses; otherwise pruned and reported as a negative ablation result).
- **Candidate B (Locked):** Best curvature-free spectral optimizer (`AngularMuown` vs. `C-Muon` vs. `MuonHyperball` vs. `NorMuon`), with `RowClip` kept vs. omitted decided deterministically by the Stage 5 matched-WD ablation on `{101..105}`.
- **Fastest Single Track 1A Baseline per Benchmark:** Selected from all symmetrically screened mandatory baseline families (`Muon`, `SOAP`, `Go-MUON SVD`, `Go-MUON PE5 no-clip`, `Lean5`, `Lion + RowClip`, `AdamW + RowClip`, `AdamW`, `OrthoGrad`, `Grokfast-EMA`, `EGD-RSVD`, `GradNorm`) by (1) lowest median $T_{\text{sustained}}^{99}$ (DNF/failure = `search_budget + 1`), breaking ties by (2) lowest collapse count, (3) lowest mean capped RMST, (4) lowest median `W_sustained_99`.

### $H_1$ (Algorithmic Speed & Stability — Locked Family $M = 6$, Conjunctive Same-Candidate Rule)
- **Primary Family ($M = 6$):** Across the 3 primary Track 1A benchmarks (`Nanda 1L p=113 30% FB`, `Power 2L [grokfast] p=97 50% BS=512`, `Power 2L [grokfast] p=97 30% BS=512`), test exactly **2 contrasts per benchmark**: (1) Locked Candidate A vs. Locked Fastest Baseline, and (2) Locked Candidate B vs. that same Locked Fastest Baseline ($N = 20$ paired seeds `{0..19}`).
- **Censoring & Ties:** Right-censored DNF or numerical failure is assigned rank value `search_budget + 1` for step tests. Exact paired Wilcoxon signed-rank uses `scipy.stats.wilcoxon(..., alternative="two-sided", zero_method="wilcox", method="exact")`.
- **Effect Size & Uncertainty:** Alongside Wilcoxon $p_{\text{Holm}}$ (Holm–Bonferroni across $M=6$), compute:
  1. Ratio of marginal medians $R = \mathrm{median}(T_{\text{cand}}) / \mathrm{median}(T_{\text{base}})$ with 10,000-resample paired **percentile** bootstrap 95% CI as the guaranteed non-degenerate primary interval (seeded deterministically with `20270101`, plus BCa when jackknife variance is strictly positive). If either arm's marginal median is right-censored ($\ge 50\%$ DNF/failure), report $R$ explicitly as `"censored / unresolved"` (never divide by `search_budget + 1`) and rely on Wilcoxon, win rate, and RMST;
  2. Paired Hodges–Lehmann pseudomedian difference and 95% bootstrap CI;
  3. **Common-horizon Restricted Mean Survival Time (RMST)** capped at `search_budget` (steps) and at a common wall-clock cap $H_W$ (seconds — avoiding meaningless step penalties in time units!);
  4. Paired win/tie/loss counts and exact binomial sign $p$;
  5. Full 7-category multinomial outcome breakdown (`qualified_no_collapse`, `qualified_after_collapse`, `crossed_collapsed_dnf`, `crossed_unstable_dnf`, `memorized_never_crossed`, `never_memorized`, `numerical_failure`).
- **Conjunctive Confirmation / Falsification Rule:** On a benchmark, $H_1$ is **confirmed** iff the **same** locked candidate (A or B) simultaneously achieves: (a) $p_{\text{Holm}} < 0.05$, (b) point estimate $R \le 0.80$ ($\ge 20\%$ median step reduction; additionally report whether upper 95% CI $< 0.80$ as a strict interval check), (c) collapse rate $\le 5\%$ ($\le 1/20$ eligible runs), AND (d) DNF/failure rate $\le 10\%$ ($\le 2/20$). Otherwise $H_1$ is **falsified** on that benchmark.

### $H_2$ (Causal Collapse Reduction — $2\times 2$ Paired Factorial)
- **Design:** `{stock_ce, log1p_ce}` $\times$ `{no_clip, RowClip}` on `Muon` and `Go-MUON` (Nanda 1L, $N=20$ paired seeds `{0..19}`), isolating loss precision at fixed clipping and clipping at fixed loss, plus 5-seed (`{0..4}`) `50,000`-step long-horizon stress test.
- **Statistical Test (Avoiding the Never-Crossing Conditioning Paradox):** Evaluate **two** co-primary paired binary endpoints over the **complete $N=20$ common risk set** using the **exact two-sided McNemar test** (`binomtest(min(b, c), b + c, 0.5)`):
  1. **Unconditional Sustained Retention (`retained_success`):** `(t_sustained_99 is not None) and (not collapsed)` (prevents rewarding a broken method that avoids collapse by failing to cross 99%);
  2. **Unconditional Post-Crossing Collapse (`post_cross_collapse`):** `(t_first_99 is not None) and collapsed`.
  Report both alongside the crossing rate (`t_first_99 is not None`), full 7-category multinomial outcome counts, clearly labeled conditional collapse rate among crossers, time-to-first-crossing penalty check ($\le 10\%$ slowdown in median $T_{\text{first}}^{99}$), and historical Fisher's exact $p$ as secondary reference.

### $H_{3a}$ & $H_{3b}$ (Decoupled Hardware Timing on RTX 5070)
- **Design (`scripts/benchmark_timing.py`):** 5 interleaved rounds (rotating execution order per round to neutralize laptop GPU thermal drift), TF32 disabled, logging GPU temperature, SM clock, power draw, and peak VRAM before and after every timed block.
- **$H_{3a}$ (Algorithmic Polar Cost):** Identical `Go-MUON` harness varying only `polar_method` (`svd` vs `polar_express` with `polar_steps ∈ {1, 2, 3, 5}`), requiring $\ge 1.3\times$ steady-state speedup and $\le 10\%$ degradation in median $T_{\text{sustained}}^{99}$ across `{101..105}`.
- **$H_{3b}$ (Systems Path Cost):** Fixed optimizer (`Muon`, `AdamW`, `AngularMuown`) comparing `eager_reference` vs `gpu_resident` (step-sync and chunk-sync) vs `cudagraph` vs `compile` (tested if available; recorded honestly as unavailable on Windows without MSVC/Triton with zero silent fallback). Report compile/capture warmup separately from steady-state ms/step AND full end-to-end wall time; requires $\ge 3\times$ steady-state speedup vs `eager_reference`.

### $H_4$ (Aligned & Causal Mechanistic Verification)
- On confirmation seeds `{0..4}` (with milestone checkpoints at `T_tr99`, `T_f99`, `T_s99`, `T_end`) plus matched `random_label_nanda` memorizer controls:
  1. Aligned pre-update $|\cos(G, W)|$ and post-update weight norms at the same diagnostic step;
  2. Actual training-loss logit gradient zero-sum error $|\mathbf{1}^\top \nabla_z \mathcal{L}_{\text{actual}}|$;
  3. **Fixed-final-frequency causal Fourier interventions** (identifying top-$K$ conjugate frequencies from the final model per Nanda et al. §5.1, measuring restricted & excluded held-out accuracy/loss across the trajectory, contrasted against **20 matched random-mode removals** of equal cardinality $K$!).

### $H_5$ (Non-Abelian Group & Order-Sensitive Generality)
- Compare Locked Candidate A, Locked Candidate B, Muon, and **Goldilocks-tuned AdamW** across $N=10$ paired seeds `{0..9}` on:
  1. **$S_5$ permutation composition** (non-abelian group, `50%`, `BS=960`, `25,000 + 10,000`), plus the Track 2 rigid spherical control across all 10 seeds (reporting exact failure/slowdown rate honestly rather than claiming universal failure);
  2. **Modular division mod 97** (order-sensitive non-commutative field operation, `50%`, `BS=512`, `10,000 + 10,000`).
- Confirmed iff the winning Track 1A candidate achieves $\ge 2\times$ reduction in median $T_{\text{sustained}}^{99}$ over tuned AdamW with exact paired Wilcoxon $p < 0.05$ and $\le 10\%$ DNF ($\le 1/10$).

### $H_6$ (Causal Component Ablations)
- Matched single-factor removals on $N=5$ seeds `{101..105}` (`10,000 + 10,000` steps on Nanda 1L; `6,000 + 10,000` steps on Power 2L `grokfast` 50%) directly testing every confound identified in `2027-01-01-optimizers.md`:
  1. `Go-MUON`: RowClip vs no-clip (**strictly at identical `lr, wd, aux_lr, aux_wd`** on both Nanda 1L and Power 2L), PE5 vs SVD, trace-preserving Che `B_bar` (`kfac_pre_normalize_b=False`) vs pre-normalized (`True`), + OrthoGrad interface.
  2. `AngularMuown`: RowClip vs no-clip (**strictly at identical `lr, wd, aux_lr, aux_wd`** on both Nanda 1L and Power 2L), angular schedule off (`angular_c=0`) vs on, **shrinkage-matched Muon** (`lr * wd == aux_lr * wd_ang`), **shrinkage-matched AngularMuown** (`aux_lr * radial_wd == lr * wd_muon`), radial warmup on vs off.
  3. `C-Muon`: `cautious_rescale="active_frac"` vs `"frobenius_match"` vs `"none"`.
  4. Haar-uniform random orthogonal control (`haar_correct=True`, matched norm & decay).
  5. Clean Track 2B two-table scaling (`scale_readout_with_embeddings=False` vs `True`).
