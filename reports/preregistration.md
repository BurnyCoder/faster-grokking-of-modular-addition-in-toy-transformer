# Pre-Registration: Surpassing State-of-the-Art Grokking Speed in Modular-Addition Toy Transformers

**Timestamp:** 2026-12-30 (Committed and pushed to GitHub **before any experimental runs exist**)  
**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Repository:** `BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer`  
**Prior Grounding:** [literature-review.md](literature-review.md), [state-of-the-art-review.md](state-of-the-art-review.md), [standardized-methods-review.md](standardized-methods-review.md).

---

## 1. Research Question

Can we surpass the current published empirical state of the art for grokking modular addition $(a+b)\bmod p$ in **unmodified canonical toy Transformers**—specifically **GO-MUON** (Che, 2026, [arXiv:2608.09763](https://arxiv.org/abs/2608.09763), 220–290 full-batch steps on mod 103/107 with post-grok collapse), **Clip to Grok (`Lion + Per-Row L2 Clip`)** (Volchkov & Rivlin, 2026, [`NiftyliuS/cliptogrok`](https://github.com/NiftyliuS/cliptogrok), 570 minibatch steps on `add-p97`), **Muon / Lean5 + `log1p`-CE** (Wang, 2026, [arXiv:2607.20512](https://arxiv.org/abs/2607.20512); Janati et al., 2026, [arXiv:2608.07436](https://arxiv.org/abs/2608.07436)), **$\perp$Grad / StableMax** (Prieto et al., 2025, [arXiv:2501.04697](https://arxiv.org/abs/2501.04697)), and **Grokfast-EMA** (Lee et al., 2024, [arXiv:2405.20233](https://arxiv.org/abs/2405.20233))—simultaneously in:
1. **Algorithmic efficiency:** optimization steps to **sustained** $\ge 99\%$ test accuracy ($T_{\text{sustained}}^{99}$), and
2. **Wall-clock efficiency:** CUDA-synchronized GPU runtime to sustained $\ge 99\%$ test accuracy ($W_{\text{sustained}}^{99}$),
while eliminating post-grokking collapse and generalizing to **non-commutative** algebraic tasks ($S_5$ permutation composition and modular division $\bmod 97$)?

---

## 2. Pre-Specified Hypotheses & Explicit Falsification Criteria

### Hypothesis $H_1$ (Algorithmic SoTA on Frozen Canonical Toy Transformers)
- **Statement:** Combining curvature-weighted spectral updates (**GO-MUON**, Che 2026) with **5-step Polar Express** (Amsel et al. 2025), **cancellation-resistant `log1p` Cross-Entropy** (Janati et al. 2026), and **per-row $\ell_2$ weight norm clipping** (`cliptogrok`) — **Candidate A** — OR combining curvature-free spectral matrix-sign orthogonalization (**Muon / NorMuon / MuonHyperball** with Polar Express) with **per-row $\ell_2$ weight norm clipping**, **`OrthoGrad`**, and **`log1p`-CE** — **Candidate B** — achieves a statistically significantly lower median $T_{\text{sustained}}^{99}$ than every reproduced single SoTA baseline (`GO-MUON` vanilla, `Lion + RowClip`, `Muon/Lean5 + log1p-CE`, `OrthoGrad + AdamW/SGD`, `StableMax + AdamW`, `Grokfast-EMA`, `EGD-RSVD`, and Goldilocks-tuned `AdamW`) on both **Nanda 1L $p=113$ (30% split, full-batch)** and **Power 2L $p=97$ (50% & 30% splits)**.
- **Falsification Criterion:** $H_1$ is **falsified** if, across $N=10$ paired confirmation seeds after independent Goldilocks $(\eta, \lambda/c)$ screening on 3 screening seeds, neither Candidate A nor Candidate B reduces median $T_{\text{sustained}}^{99}$ by **$\ge 20\%$** relative to the fastest single reproduced baseline with Holm–Bonferroni corrected paired Wilcoxon $p < 0.05$, OR if either candidate suffers a post-crossing collapse rate $> 10\%$ (i.e. $>1/10$ seeds dropping below $95\%$ after crossing $99\%$).

### Hypothesis $H_2$ (Causal Cure of Post-Grokking Collapse at the Representation–Readout Interface)
- **Statement:** Replacing stock `float32` `F.cross_entropy` with cancellation-resistant `log1p` Cross-Entropy (or `StableMax`) and/or applying per-row $\ell_2$ clipping / `OrthoGrad` at the readout interface eliminates the post-grokking collapses observed in vanilla `GO-MUON` (`2608.09763` §5.2) and `Muon` (`2608.07436` §3) across a mandatory post-crossing stability horizon ($\ge 2{,}000$ steps post-crossing), without increasing $T_{\text{first}}^{99}$.
- **Falsification Criterion:** $H_2$ is **falsified** if the stabilized variants still exhibit post-crossing drops below $95\%$ on $>1/10$ seeds OR fail to reduce collapse rate relative to stock-CE `GO-MUON` / `Muon` (Fisher exact $p \ge 0.05$), OR if `log1p`-CE increases median $T_{\text{first}}^{99}$ by $>10\%$.

### Hypothesis $H_3$ (Wall-Clock & Compute SoTA via Polar Express + GPU-Resident Execution)
- **Statement:** Replacing exact compact SVD in GO-MUON with 5-step **Polar Express** (`arXiv:2505.16932`) and eliminating per-step CPU–GPU transfers, `.item()` host syncs, and eager kernel overhead via GPU-resident tensors + `torch.compile` / `torch.cuda.CUDAGraph` reduces CUDA-synchronized wall-clock time $W_{\text{sustained}}^{99}$ by $\ge 1.5\times$ over exact-SVD GO-MUON and $\ge 3\times$ over reference PyTorch training loops at matched or better $T_{\text{sustained}}^{99}$.
- **Falsification Criterion:** $H_3$ is **falsified** if Polar Express degrades median $T_{\text{sustained}}^{99}$ by $>15\%$ vs. exact-SVD GO-MUON OR fails to achieve $\ge 1.5\times$ steady-state wall-clock reduction over exact-SVD GO-MUON / $\ge 3\times$ over reference loops on our NVIDIA RTX 5070.

### Hypothesis $H_4$ (Mechanism Verification via Orbit-Safe Progress Measures)
- **Statement:** Accelerated grokking under Candidate A and Candidate B corresponds to (a) faster reduction of Nanda top-5 DFT restricted loss and faster rise of excluded loss, (b) suppression of radial Naïve Loss Minimization alignment $|\cos(G, W)|$ near zero training loss, and (c) convergence to lower spectral norm $\|\mathbf{W}\|_2$ without triggering `float32` CE zero-sum violations ($|\mathbf{1}^\top g| < 10^{-5}$).
- **Falsification Criterion:** $H_4$ is **falsified** if the fastest candidate shows higher $|\cos(G, W)|$ during the post-memorization window than AdamW/Muon baselines or fails to show accelerated top-5 DFT restricted-loss decay prior to $T_{\text{sustained}}^{99}$.

### Hypothesis $H_5$ (Generality on Non-Commutative Controls vs. Abelian Shortcuts)
- **Statement:** Candidate A and Candidate B generalize beyond commutative modular addition, significantly accelerating **non-abelian $S_5$ permutation composition** ($|S_5|=120$) and **non-commutative modular division $(a \cdot b^{-1}) \bmod 97$** relative to tuned AdamW, whereas abelian architectural constraints (rigid spherical residuals, Track 2) fail on $S_5$ (replicating Yıldırım `2603.05228` Table 4).
- **Falsification Criterion:** $H_5$ is **falsified** if our winning optimizer fails to achieve $\ge 2\times$ median $T_{\text{sustained}}^{99}$ speedup over Goldilocks-tuned AdamW (or fails $>20\%$ of seeds) on $S_5$ or modular division $\bmod 97$.

### Hypothesis $H_6$ (Causal Component Necessity via Factorial Ablations)
- **Statement:** Each active component of the winning candidate (curvature pullback $P_A, P_B$ or spectral polar orthogonalization, per-row $\ell_2$ norm control, and `log1p`-CE / `OrthoGrad` interface stabilization) contributes measurably to either speed ($T_{\text{sustained}}^{99}$, $W_{\text{sustained}}^{99}$) or post-grok stability; any component showing zero or negative marginal benefit in ablations will be explicitly pruned and reported as a negative result.
- **Falsification Criterion:** Any component whose removal improves or leaves unchanged (within 95% CI) *both* $T_{\text{sustained}}^{99}$ and collapse rate is declared unnecessary.

---

## 3. Primary & Secondary Metrics

- **Primary Algorithmic Metric:** $T_{\text{sustained}}^{99}$ — earliest evaluation step $t$ such that held-out test accuracy $\ge 99.0\%$ AND remains $\ge 99.0\%$ for **all** subsequent evaluations through the post-crossing stability horizon $H(t) = \min(\text{budget}, \max(2 t, t + 2{,}000))$ (for budgets where $t + 2{,}000 \le \text{budget}$, every crossing is verified for at least 2,000 additional steps!).
- **Co-Primary Systems Metric:** $W_{\text{sustained}}^{99}$ — CUDA-synchronized wall-clock seconds from step 0 to $T_{\text{sustained}}^{99}$ (reporting steady-state time and one-time `torch.compile`/graph capture warmup separately), alongside ms/step and estimated FLOPs-to-grok.
- **Secondary Metrics:** $T_{\text{sustained}}^{95}$, $T_{\text{first}}^{95}$, $T_{\text{first}}^{99}$, $T_{\text{train}}^{99}$, grokking delay $\Delta T = T_{\text{sustained}}^{99} - T_{\text{train}}^{99}$, post-crossing min test accuracy, collapse count, $\text{DNF}_{\text{tr}}$ (did not reach 99% train acc), $\text{DNF}_{\text{te}}$ (memorized, did not reach sustained 99% test acc), RMST over budget, top-5 DFT restricted & excluded loss, Fourier Gini & $\overline{\text{IPR}}_2$, $\|\mathbf{W}\|_{\text{RMS}}$, $\|\mathbf{W}\|_2$, $\cos(G, W)$, $|\mathbf{1}^\top g|$, and float64 training-only linear probe accuracy on any collapsed checkpoint.

---

## 4. Datasets, Architectures & Controls

1. **Primary Benchmark:** Nanda 1L causal Transformer (`d_model=128, n_heads=4, d_mlp=512`, ReLU, no LN, bias-free, 113 output classes) on $(a+b)\bmod 113$, 30% train / 70% test, full-batch.
2. **Co-Primary Benchmark:** Power 2L Pre-LN causal Transformer (`d_model=128, n_heads=4, d_mlp=512`, GELU, `ln_1/ln_2/ln_f`) on $(a+b)\bmod 97$, both 50% train (BS=512 and full-batch) and hard 30% train splits.
3. **Negative & Generalization Controls:**
   - Non-abelian $S_5$ composition ($14{,}400$ pairs, 50% split BS=960 on Power 2L & 30% split full-batch on 1L).
   - Non-commutative modular division $(a\cdot b^{-1})\bmod 97$ ($9{,}312$ pairs).
   - Random-label anti-leakage control (expected test acc $\approx 1/p$).
   - Random-orthogonal update control (same Frobenius norm as Polar Express, random orthogonal matrices).

---

## 5. Analysis Plan & Pre-/Post-Hoc Tracking

- **Screening vs. Confirmation Split:** Hyperparameter Goldilocks grids ($\eta \times \{\lambda, c\}$) are tuned strictly on **3 screening seeds `{101, 102, 103}`** (never reused in confirmation!). All confirmatory headline comparisons run on **10 disjoint paired confirmation seeds `{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}`** sharing identical initialization and identical train/test splits per seed across methods.
- **Statistical Tests:** Median + 95% percentile bootstrap CI ($B = 10{,}000$), IQR, P95, RMST, two-sided paired Wilcoxon signed-rank test (DNF right-censored at `budget + 1`), Cliff's $\delta$, Fisher exact test for collapse rates, and Holm–Bonferroni multiple-comparison correction across primary contrasts.
- **Pre-/Post-Hoc Discipline:** Any experiment or hyperparameter added after inspecting Stage 1–6 results will be explicitly labeled **Post-Hoc / Exploratory** in `reports/runs.md`, `reports/experiments/`, and `reports/paper.pdf`, and confirmed on fresh held-out seeds `{200..209}` before entering confirmatory tables.
