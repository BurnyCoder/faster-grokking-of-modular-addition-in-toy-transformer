# Standardized Methods Review: Benchmarks, Metrics, Controls & Statistical Protocol for Grokking Research

**Date:** 2026-12-30  
**Objective:** Establish exact, field-standard definitions for tasks, architectures, numerical precision, stability-aware speed metrics, mechanistic progress measures, negative controls, and statistical testing so every experimental claim in this project is reproducible, leakage-free, and immune to known confounders in the grokking literature.

---

## 1. Canonical Benchmarks & Control Tasks

To ensure direct comparability with both major branches of the toy-transformer grokking literature while ruling out task-specific shortcuts:

### 1.1 Primary Headline Benchmark — Nanda et al. (2023) 1-Layer Modular Addition
- **Reference:** Nanda et al. ([arXiv:2301.05217](https://arxiv.org/abs/2301.05217) §3, App. A); Janati et al. ([arXiv:2608.07436](https://arxiv.org/abs/2608.07436) §2, App. M). (Note: Hampton et al., [arXiv:2611.03156](https://arxiv.org/abs/2611.03156) §S1.1 uses an unmasked bidirectional 1L variant.)
- **Task:** $(a + b) \bmod 113$, all $p^2 = 12{,}769$ ordered pairs, input tokens `[a, b, =]` ($d_{\text{vocab}} = 114$, output classes $113$ — avoiding an unused `=` class in output logits per Che `2608.09763` §5.2 and Nanda `2301.05217` App. A).
- **Split:** Strictly disjoint **30% train ($\lfloor 0.3 \times 12{,}769 \rfloor = 3{,}830$ pairs) / 70% test (8,939 pairs)**, full-batch updates (1 epoch = 1 optimization step).
- **Architecture (`NandaTransformer`):** 1-layer causal decoder-only Transformer, $d_{\text{model}} = 128$, 4 attention heads ($d_{\text{head}} = 32$), $d_{\text{mlp}} = 512$, ReLU activation, **no LayerNorm**, fully bias-free projections (exact 226,048 params matching Janati et al. `2608.07436` / `Na00s/muon-grokking`; note Nanda App. A adds +640 MLP bias params = 226,688).

### 1.2 Co-Primary Benchmark — Power et al. (2022) / Grokfast / ClipToGrok 2-Layer Modular Addition
- **Reference:** Power et al. ([arXiv:2201.02177](https://arxiv.org/abs/2201.02177) App. A.1.2); Lee et al. ([arXiv:2405.20233](https://arxiv.org/abs/2405.20233) App. B.1); Volchkov & Rivlin ([`NiftyliuS/cliptogrok`](https://github.com/NiftyliuS/cliptogrok)).
- **Task:** $(a + b) \bmod 97$, all $p^2 = 9{,}409$ ordered pairs, 5-token equations `[a, +, b, =, c]` (predicting $c$ from `[a, +, b, =]`, vocab 99, loss/accuracy strictly on final position).
- **Splits & Batching:**
  - **Standard 50% train (4,704) / 50% test (4,705)** with minibatch size `512` (~10 steps/epoch) for direct apples-to-apples comparison against `cliptogrok` (`570` steps) and `grokfast`, PLUS full-batch comparison to separate batch-noise effects.
  - **Hard 30% train (2,822) / 70% test (6,587)** split to verify speedup persists in the data-scarce regime (following `cliptogrok` 25/75 and Kazanskii `2607.11666` 30/70).
- **Architecture (`PowerTransformer`):** 2-layer Pre-LN causal decoder-only Transformer, $d_{\text{model}} = 128$, 4 attention heads, $d_{\text{mlp}} = 512$, GELU activation, LayerNorm (`ln_1`, `ln_2`, `ln_f`), linear head ($\sim 422\text{K}$ params, matching `ironjr/grokfast` and `NiftyliuS/cliptogrok` verbatim).

### 1.3 Mandatory Negative & Generalization Controls
1. **Non-Commutative Group Control ($S_5$ Permutation Composition):** $|S_5| = 120$, $14{,}400$ ordered pairs $(a, b) \mapsto b \circ a$ (non-abelian, $a \circ b \neq b \circ a$), 50% split (Power 2L, matching `cliptogrok` BS=960) and 30% split (1L, matching Yıldırım `2603.05228` Table 4). Catches commutativity-dependent cheats (e.g., uniform CBOW attention or rigid hypersphere constraints that fail 0/10 on $S_5$).
2. **Non-Commutative Modular Division Control:** $(a \cdot b^{-1}) \bmod 97$ ($b \neq 0$, $9{,}312$ pairs), verifying speedup transfers to inverse-dependent non-symmetric arithmetic.
3. **Random-Label Anti-Leakage Control:** Randomly permuted targets on the exact same train/test indices; test accuracy MUST remain at chance ($1/p \approx 0.88\%$–$1.03\%$) while train accuracy reaches 100%, verifying zero train/test contamination.
4. **Random-Orthogonal / Shuffled-Direction Control:** Replaces structured polar orthogonalization with random orthogonal perturbations of matched Frobenius norm to verify speedup is not mere noise injection.

---

## 2. Numerical Precision & Separation of Experimental Tracks

### 2.1 Controlling `float32` Cross-Entropy Artifacts
Both Janati et al. ([arXiv:2608.07436](https://arxiv.org/abs/2608.07436) §4.4, building on Liu et al., [arXiv:2605.06152](https://arxiv.org/abs/2605.06152)) and Hampton et al. ([arXiv:2611.03156](https://arxiv.org/abs/2611.03156) §2.2, 3.7) independently proved that PyTorch's default `float32` `F.cross_entropy` loses target-class gradient precision once the log-sum-exp margin $m = z_y - \log\sum_{j \neq y} e^{z_j}$ reaches $15.4\text{--}16.6$, simultaneously causing artificial baseline slingshots AND Muon post-grokking collapse. Therefore:
- We implement **Barron et al. ([arXiv:2610.31642](https://arxiv.org/abs/2610.31642)) cancellation-resistant `softplus-logsumexp` Cross-Entropy** ($\mathcal{L} = \operatorname{softplus}(\operatorname{logsumexp}_{j \neq y}(z_j - z_y))$ computed via exact non-target logit gather — generalizing Janati et al.'s piecewise `log1p` fix — keeping model matmuls in exact `float32` with TF32 disabled), AND explicitly audit stock `float32` `F.cross_entropy` vs. `log1p`-CE vs. exact `float64`-CE vs. `StableMax`.
- All evaluation losses are additionally audited in `float64` alongside a **Softmax Collapse detector** measuring the fraction of training samples where stock `float32` log-probabilities underflow or violate $\mathbf{1}^\top g = 0$ by $>10^{-4}$.

### 2.2 Strict Two-Track Separation (Preventing Architecture & Init-Scale Confounds)
- **Track 1A (Strictly Frozen Canonical Architecture + Identical Standard Initialization $W_0$ + Cross-Entropy):** Zero modifications to `NandaTransformer` or `PowerTransformer` AND identical standard initialization $W_0$ per seed (`init_norm=None` for all clipping methods!). Varies ONLY optimizer / gradient transform / post-step per-row clipping / numerical CE accuracy.
- **Track 1B (Strictly Frozen Canonical Architecture + Alternative Loss / Rep Regularizer):** Adds `StableMax`, `Harmonic Loss`, or `R2G` (derangement, batch-normalized, `{a, b, =}` input values only — zero target leakage).
- **Track 2 (Matched Controlled Initialization & Readout Geometry, Vetted on $S_5$):** Evaluates `project_to_sphere(c)` (`cliptogrok` init) and `1/16` embedding init + normalized readout (`2611.03156`) applied **equally to ALL baselines and candidates**, plus rigid Spherical topology negative control on $S_5$.

---

## 3. Standardized Metrics

### 3.1 Stability-Aware Speed Metrics (Preventing Collapse-Hacking & Step-Hacking)
Following Wang ([arXiv:2607.20512](https://arxiv.org/abs/2607.20512)), Manir & Rupa ([arXiv:2603.25009](https://arxiv.org/abs/2603.25009)), and Janati et al. ([arXiv:2608.07436](https://arxiv.org/abs/2608.07436)):
1. **Primary Algorithmic Metric — Sustained Grokking Step ($T_{\text{sustained}}^{99}$):** Every run executes `total_budget = search_budget + H_min` ($H_{\min} = 10{,}000$ steps confirmatory; $5{,}000$ screening; zero truncation loophole). $T_{\text{sustained}}^{99}$ is the earliest evaluation step $t \le \text{search\_budget}$ at which held-out test accuracy $\ge 99.0\%$ **and remains $\ge 99.0\%$ at every evaluation in $[t, t + H_{\min}]$** (evaluated every 10 steps for $t \le 2{,}000$, every 50 steps thereafter, plus an every-step train-acc $<99\%$ drop trigger). We also report $T_{\text{sustained}}^{95}$.
2. **Co-Primary Systems Metric — Wall-Clock Time to Sustained Grokking ($W_{\text{sustained}}^{99}$):** CUDA-synchronized wall-clock seconds (`torch.cuda.synchronize()`, TF32 disabled, excluding eval/diagnostic overhead) from step 0 to $T_{\text{sustained}}^{99}$ on the **identical GPU-resident harness** across all methods, paired with ms/step, epochs, and estimated FLOPs-to-grok (`H3b` isolates systems speedups separately).
3. **Secondary Diagnostics:**
   - First-crossing steps $T_{\text{first}}^{95}$, $T_{\text{first}}^{99}$, memorization step $T_{\text{train}}^{99}$, and grokking delay $\Delta T = T_{\text{sustained}}^{99} - T_{\text{train}}^{99}$.
   - Post-crossing retention metrics: post-crossing minimum test accuracy, collapse count, and **DNF breakdown** separating $\text{DNF}_{\text{tr}}$ from $\text{DNF}_{\text{te}}$.

### 3.2 Mechanistic Progress Measures (Orbit-Average-Safe & Distribution-Aware)
Respecting Janati et al. (`2608.07436` §5, App. K–L) and Wang (`2607.20512` §4) — both the orbit-average memorizer trap AND Muon/Go-MUON's distributed 21–55-pair Fourier spectra:
1. **Task-Aligned $(k,k)$ Addition-Family Non-Constant Power Share:** Separates genuine Fourier circuits (28%–91%) from lookup-table memorizers (~1.05%) without suffering the orbit-average trap.
2. **Adaptive $K_{95}$ & Multi-Prefix Restricted/Excluded Loss ($K \in \{5, 10, 20\}$):** Minimum descending-power prefix of $(k,k)$ pairs required for 95% accuracy, plus Nanda restricted/excluded loss at $K \in \{5, 10, 20\}$.
3. **Disambiguated Fourier Concentration:** Report BOTH **IPR concentration** ($\mathrm{IPR}_{\text{conc}} = \sum_i q_i^2$) and **effective mode count** ($N_{\text{eff}} = 1 / \sum_i q_i^2$), plus Gini coefficient of $W_E$ and $W_L$.
4. **Weight & Update Geometry:** RMS weight norm $\|\mathbf{W}\|_{\text{RMS}}$, spectral norm $\|\mathbf{W}\|_2$, effective singular rank $\exp(H(\sigma))$, radial NLM cosine alignment $\cos(\mathbf{g}_t, \mathbf{w}_t)$, and `float32` CE zero-sum error $|\mathbf{1}^\top g|$.
5. **Raw-Feature Training-Only Linear Probe (`2608.07436` §4.2):** Fitted in `float64` strictly on training activations on any collapsed checkpoint.

---

## 4. Hyperparameter Fairness & Statistical Rigor Protocol

1. **Matched $(\eta, \lambda/c)$ Goldilocks Screening (`2603.25009`):** Every optimizer family undergoes independent grid screening strictly on disjoint screening seeds **`{101, 102, 103}`** with deterministic selection rules before touching confirmation seeds.
2. **Paired Multi-Seed Confirmation ($N = 20$):** All headline confirmatory comparisons run on **$N = 20$ untouched paired seeds `{0..19}`** (identical $W_0$ and identical train/test splits per seed across Track 1A methods), providing full statistical power ($p_{\min} = 1.9 \times 10^{-6}$ for Wilcoxon; Fisher's exact distinguishes `0/20` vs `5/20` at $p = 0.047$).
3. **Non-Parametric Inference & Locked Primary Family ($M = 6$):** Report **median [95% percentile bootstrap CI, $B = 10{,}000$]**, **IQR**, **P95**, **success rate ($k/N$)**, and **RMST**. Apply two-sided **paired Wilcoxon signed-rank tests** (DNF right-censored at `search_budget + 1`), **Cliff's $\delta$**, and **Holm–Bonferroni** correction strictly across the locked $M = 6$ primary contrasts (Candidate A & B vs. fastest single baseline across the 3 primary benchmark regimes).
4. **Zero Hand-Typed Numbers:** Every summary table, figure, LaTeX macro, README comparison, and GitHub Pages chart is regenerated programmatically from raw `results/*.json` artifacts via `uv run python scripts/regenerate_all.py`.
