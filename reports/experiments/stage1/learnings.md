# Stage 1 Learnings (`reports/experiments/stage1/learnings.md`)

**Date:** 2026-12-30  
**Scope:** Engineering profiling, hyperparameter physics, and empirical discoveries from Stage 1 (`seed=101` informal debugging probes + official `S1-01` 10,000-step pilot + Adversarial Review #3).

---

## 1. Systems Profiling & Precision Tradeoffs
- **Issue Observed:** The initial aborted Rev. 2 in-grid `S1-01` attempt (`logs/S1-01_*_170328.log`) ran at ~`65 ms/step` on RTX 5070.
- **Root Cause Found via Informal GPU Microbenchmark (to be formally JSON-logged in Stage 5 `H_3b`):** Consumer GeForce RTX 5070 `float64` GEMMs are ~`50×` slower than `float32`, and unbatched CUDA cuSOLVER `eigh` on ten `128x128` K-FAC factors is ~`4.8×` slower than batched CPU `float64` `eigh`.
- **Fix Applied & Audited (`src/fastgrok/optimizers.py`, Review #3 M1/M2):**
  - Replaced `float64` token-by-feature Gram GEMMs with max-abs-normalized `float32` GEMMs (`_normalized_gram_fp64`) followed by `float64` OAS shrinkage, and batched same-dimension `eigh` via `inv_fourth_root_spd_batch` (CPU `float64` `eigh` for `d <= 256`, CUDA for `d > 256`). Step latency dropped to **`48.48 ms/step`** in logged `S1-01` JSON.
  - **Honest Numerical Precision Finding (Review #3 M2):** While batched CPU vs. CUDA `float64` `eigh` matches to **`2.21e-9`**, forming normal equations in `float32` introduces `~1e-7–8e-7` relative error on OAS covariances which amplifies to up to **`2.44e-3`** relative perturbation on $P_A = \mathrm{OAS}(A)^{-1/4}$ for heavily spiked Layer-0 attention activations (`N=11,490`). We will formally ablate `fp32` vs `fp64` Gram in Stage 5.
  - **Resume Precision Fix (Review #3 M1):** PyTorch's base `Optimizer.load_state_dict()` silently casts all floating state tensors to `param.dtype` (`float32`), truncating `Go-MUON`'s `B_bar`. Explicitly preserving `torch.float64` in `GoMuonOptimizer.load_state_dict()` restored exact `0.0` resume parity.

## 2. Hyperparameter & Mechanistic Physics Observed on Unnormalized Nanda 1L
*(Note per Adversarial Review #3 C2: Intermediate `seed=101` debugging probes below were unpersisted exploratory runs used only to understand the failed Rev. 2 in-grid pilot `170328.log` and design the symmetric Rev. 3 Pre-Confirmation Grid Amendment; every quantitative comparison will be formally reproduced with persisted raw JSON in Stage 2 and Stage 5.)*

1. **In-Grid Rev. 2 Pilot Stalled (`170328.log`), Motivating Symmetric Rev. 3 Expansion:**
   - Under the original Rev. 2 grid (`c=1.75, wd=0.05, aux_lr=1e-3, aux_wd=0.1`), `S1-01` stalled at `87.45%` (step `2,000`) / `86.74%` (step `3,150`). Informal `seed=101` probes across `c ∈ {1.25..4.0, None}` indicated that tight clipping (`c <= 2.5`) truncates required neuron row norms (`~3.0–3.5`) in bias-free unnormalized [Nanda 1L](https://arxiv.org/abs/2301.05217) (unlike Pre-LN [Power 2L](https://arxiv.org/abs/2201.02177) used in [`NiftyliuS/cliptogrok`](https://github.com/NiftyliuS/cliptogrok)), whereas `c=4.0` accelerated generalization without capping accuracy.
2. **Spectral Decoupled Weight Decay Equilibrium Law:**
   - Because spectral updates have fixed norm $\propto \eta$ independent of $\|W\|$, decoupled decay $-\eta \lambda W$ pins equilibrium norm at $\|W\|_{\text{eq}} \propto 1/\lambda$ independently of $\eta$. Informal probes with $\lambda \in \{0.5, 0.8, 1.0\}$ eroded accuracy even as `train_loss` decreased (with the `float64` linear probe dropping alongside test accuracy—diagnosing weight-decay circuit erosion distinct from `float32` CE softmax collapse).
3. **Cancellation-Resistant [`log1p`-CE](https://arxiv.org/abs/2610.31642) Validated Directly in Logged `S1-01` JSON:**
   - Raw `S1-01` JSON verified `train_loss_fp64 = 3.16e-15` at step `170` (margin far past `float32` collapse at `m ≈ 15.4`, where stock `float32` CE exhibited `94.5%` softmax-collapse fraction and `0.235` relative gradient error at step `10,000`), yet `S1-01` experienced **0 collapses (`<95%`)** over all `10,000` steps.
4. **Mechanistic Interpretation Fix (Review #3 M4):**
   - An untrained random `nn.Embedding(114, 128)` already has `embed_n_eff = 55.57 / 56`; thus the decisive evidence of learned distributed Fourier circuits in `S1-01` is the **1,760× surge in task-aligned 2D `(k,k)` logit power share** (`0.03%` at step 0 → `52.8%` at step 10,000) paired with adaptive prefix accuracy (`k5 = 12.3%`, `k10 = 90.7%`, `k20 = 100.0%`, `K_95 = 11`; cf. [Janati et al., 2026](https://arxiv.org/abs/2608.07436)).
5. **Honest Stage 1 Limitation & Next Action:**
   - Logged `S1-01` achieved `T_sustained_95 = 610` (`30.97 s`), `T_first_99 = 1,460`, `final_test_acc = 99.47%`, and **0 collapses**, but 13 of 215 post-crossing evals dipped `0.01–0.40` pp below `99.00%` (`T_sustained_99 = DNF`). Stage 2 & Stage 3 will symmetrically screen ALL baselines and curvature-free spectral candidates under the Rev. 3 grid on `{101, 102, 103}`.
