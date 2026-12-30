# Standardized Methods Review: Benchmarks, Metrics, Controls & Statistical Protocol for Grokking Research

**Date:** 2026-12-30  
**Objective:** Establish exact, field-standard definitions for tasks, architectures, numerical precision, stability-aware speed metrics, mechanistic progress measures, negative controls, and statistical testing so every experimental claim in this project is reproducible, leakage-free, and immune to known confounders in the grokking literature.

---

## 1. Canonical Benchmarks & Control Tasks

To ensure direct comparability with both major branches of the toy-transformer grokking literature while ruling out task-specific shortcuts:

### 1.1 Primary Headline Benchmark — Nanda et al. (2023) 1-Layer Modular Addition
- **Reference:** Nanda et al. ([arXiv:2301.05217](https://arxiv.org/abs/2301.05217) §3, App. A); Janati et al. ([arXiv:2608.07436](https://arxiv.org/abs/2608.07436) §2); Hampton et al. ([arXiv:2611.03156](https://arxiv.org/abs/2611.03156) §2.2).
- **Task:** $(a + b) \bmod 113$, all $p^2 = 12{,}769$ ordered pairs, input tokens `[a, b, =]` ($d_{\text{vocab}} = 114$, output classes $113$ — avoiding an unused `=` class in output logits per Che `2608.09763` §5.2 and Nanda `2301.05217` App. A).
- **Split:** Strictly disjoint **30% train (3,830 pairs) / 70% test (8,939 pairs)**, full-batch updates (1 epoch = 1 optimization step).
- **Architecture (`NandaTransformer`):** 1-layer causal decoder-only Transformer, $d_{\text{model}} = 128$, 4 attention heads ($d_{\text{head}} = 32$), $d_{\text{mlp}} = 512$, ReLU activation, **no LayerNorm**, bias-free projections (226,048 params; matches `Na00s/muon-grokking` and Nanda et al. App. A).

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
Both Janati et al. ([arXiv:2608.07436](https://arxiv.org/abs/2608.07436) §4.4) and Hampton et al. ([arXiv:2611.03156](https://arxiv.org/abs/2611.03156) §2.2, 3.7) independently proved that PyTorch's default `float32` `F.cross_entropy` loses target-class gradient precision once the log-sum-exp margin $m = z_y - \log\sum_{j \neq y} e^{z_j}$ reaches $15.4\text{--}16.6$, simultaneously causing artificial baseline slingshots AND Muon post-grokking collapse. Therefore:
- We implement **cancellation-resistant `log1p` Cross-Entropy** ($\mathcal{L} = \operatorname{softplus}(\operatorname{logsumexp}_{j \neq y}(z_j - z_y))$ computed via exact margin shifting, keeping forward/backward model matmuls in `float32`) AND explicitly audit stock `float32` `F.cross_entropy` vs. `log1p`-CE vs. `StableMax` as a controlled experimental variable.
- All evaluation losses are additionally audited in `float64` alongside a **Softmax Collapse detector** measuring the fraction of training samples where stock `float32` log-probabilities underflow or violate $\mathbf{1}^\top g = 0$ by $>10^{-4}$.

### 2.2 Strict Two-Track Separation (Preventing Architecture vs. Optimizer Confounds)
- **Track 1A (Strictly Frozen Canonical Architecture + Cross-Entropy Loss):** Zero modifications to `NandaTransformer` or `PowerTransformer`. Varies ONLY optimizer / gradient transform / per-row weight norm control / numerical CE accuracy (`AdamW`, `Grokfast-EMA`, `OrthoGrad+AdamW`, `Muon`, `Lean5`, `PolarExpress-Muon`, `NorMuon`, `MuonHyperball`, `AngularMuown`, `C-AdamW`, `C-Muon`, `EGD-RSVD`, `Lion+Clip`, `GO-MUON`, and our unified combinations).
- **Track 1B (Strictly Frozen Canonical Architecture + Alternative Loss / Rep Regularizer):** Adds `StableMax`, `Harmonic Loss`, `R2G` (adapted cleanly to `{a, b, =}` without target leakage!), or `GeomDR` on top of the frozen architecture.
- **Track 2 (Controlled Architectural / Init Modifications, Vetted on $S_5$):** Evaluates initialization scaling ($1/16$ embedding init per `2611.03156`, sphere init per `cliptogrok`) and normalized readout / spherical constraints, explicitly cross-checked on $S_5$ and modular division.

---

## 3. Standardized Metrics

### 3.1 Stability-Aware Speed Metrics (Preventing Collapse-Hacking & Step-Hacking)
Following Wang ([arXiv:2607.20512](https://arxiv.org/abs/2607.20512)), Manir & Rupa ([arXiv:2603.25009](https://arxiv.org/abs/2603.25009)), and Janati et al. ([arXiv:2608.07436](https://arxiv.org/abs/2608.07436)):
1. **Primary Algorithmic Metric — Sustained Grokking Step ($T_{\text{sustained}}^{99}$):** Earliest optimization step $t$ at which held-out test accuracy $\ge 99.0\%$ **and remains $\ge 99.0\%$ at every evaluation through a mandatory post-crossing stability horizon** ($\max(2 t, t + 2{,}000)$ steps, or end of budget $\ge 2{,}000$ steps post-crossing). We also report $T_{\text{sustained}}^{95}$ for direct comparability with `cliptogrok` / `grokfast` / `muon-grokking-frontier`.
2. **Co-Primary Systems Metric — Wall-Clock Time to Sustained Grokking ($W_{\text{sustained}}^{99}$):** CUDA-synchronized wall-clock seconds (`torch.cuda.synchronize()`) from step 0 to $T_{\text{sustained}}^{99}$ on our NVIDIA RTX 5070 (excluding one-time dataset generation, and reporting `torch.compile` warmup time separately alongside steady-state run time!), paired with mean ms/step and estimated total FLOPs-to-grok so expensive per-step inner loops cannot step-hack.
3. **Secondary Diagnostics:**
   - First-crossing steps $T_{\text{first}}^{95}$, $T_{\text{first}}^{99}$, memorization step $T_{\text{train}}^{99}$, and grokking delay $\Delta T = T_{\text{sustained}}^{99} - T_{\text{train}}^{99}$.
   - Post-crossing retention metrics: post-crossing minimum test accuracy, number/fraction of sub-95% collapse evaluations, and **DNF breakdown** separating $\text{DNF}_{\text{tr}}$ (failed to memorize) from $\text{DNF}_{\text{te}}$ (memorized, failed to grok within budget).

### 3.2 Mechanistic Progress Measures (Orbit-Average-Safe)
Respecting Janati et al. (`2608.07436` App. K–L)'s proof that full-family $(k,k)$ Fourier projection is passed at 100% by a pure lookup-table memorizer:
1. **Nanda Top-$K$ DFT Restricted & Excluded Loss (`2301.05217` §5.1):** Restricting 2D DFT of logits strictly to the **top-$K$ ($K=5$) key frequency pairs** (identified post-hoc or via top-5 $W_E$ spectral energy) and measuring excluded loss on the training set.
2. **Fourier Concentration:** Gini coefficient and Inverse Participation Ratio ($\overline{\text{IPR}}_2$, Gromov `2301.02679` Eq. 21) of $W_E$ and neuron-logit map $W_L$.
3. **Weight & Update Geometry:** RMS weight norm $\|\mathbf{W}\|_{\text{RMS}}$ (`2603.25009` Exp. 6), max singular value / spectral norm $\|\mathbf{W}\|_2$ (`2607.20512` §4), effective singular-value rank $\exp(H(\sigma))$, and **radial NLM cosine alignment** $\cos(\mathbf{g}_t, \mathbf{w}_t) = \frac{\langle \mathbf{g}_t, \mathbf{w}_t \rangle}{\|\mathbf{g}_t\|_2 \|\mathbf{w}_t\|_2}$ (`2501.04697`).
4. **Raw-Feature Training-Only Linear Probe (`2608.07436` §4.2):** On any run exhibiting post-grokking collapse, fit a float64 linear probe strictly on training activations to distinguish genuine internal circuit destruction from representation–readout interface failure.

---

## 4. Hyperparameter Fairness & Statistical Rigor Protocol

1. **Matched $(\eta, \lambda)$ Goldilocks Tuning (`2603.25009`):** Every optimizer family (including canonical AdamW!) receives a matched screening grid over learning rate $\eta$ and weight decay $\lambda$ (or clipping radius $c$) on a dedicated screening seed set (3 seeds) before confirmation, ensuring zero strawman baselines.
2. **Paired Multi-Seed Confirmation:** All headline comparisons use **$N = 10$ matched seeds** (identical model initialization + identical train/test partition across methods per seed!).
3. **Non-Parametric Inference & Multiple-Comparison Control:** Because grokking times are heavily right-skewed and may include right-censored DNF runs:
   - Report **median [95% percentile bootstrap CI, $B = 10{,}000$]**, **IQR**, **P95**, **success rate ($k/N$)**, and **Restricted Mean Survival Time (RMST)** over the step budget (`2611.03156`).
   - Conduct **paired Wilcoxon signed-rank tests** (two-sided, paired on exact seeds, treating DNF as censored at budget + 1) with **Cliff's $\delta$** effect sizes and **Holm–Bonferroni** family-wise error correction across all primary pairwise comparisons.
4. **Zero Hand-Typed Numbers:** Every summary table, figure, LaTeX macro, README comparison, and GitHub Pages chart is regenerated programmatically from raw `results/*.json` artifacts via a single command (`uv run python scripts/regenerate_all.py`).
