# Independent Adversarial Code, Math & Harness Review #2 (Campaign v2 Pre-Run)

**Date:** 2027-01-01  
**Scope:** Full source, math, statistical, and CUDA systems audit of Phase A Campaign v2 code (`src/fastgrok/{config,data,models,optimizers,metrics,pipeline,trainer,stats}.py`, `src/fastgrok/vendor/norms.py`, `scripts/{benchmark_timing,run_v2}.py`, `tests/test_v2_*.py`) prior to launching Stage 4R.

## Findings Caught and Resolved Before Launching Training

1. **CRITICAL CUDA Bug Caught in `polar_factor()` (`src/fastgrok/optimizers.py`):**
   - `dummy[0, 0] = 1.0` performed an implicit unpinned CPU-to-GPU scalar copy, crashing CUDA Graph capture for `Muon` in `benchmark_timing.py`.
   - **Fixed:** Replaced with `dummy[:1, :1].fill_(1.0)` (100% GPU-resident, zero host transfer). Re-verified on RTX 5070: `H3b_muon_cudagraph` captures and replays cleanly (`10.15 ms/step` vs `25.36 ms/step` eager, zero errors/warnings).
2. **Baseline Coverage & Hyperparameter Parity (`scripts/run_v2.py`):**
   - `build_v2_s4r_nanda` initially had `aux_lr=3e-3` on `SOAP lr=6e-3` (whereas historical `S3-04_base_soap_lr6e-3_wd3.0_s101.json` used `aux_lr=6e-3`) and omitted `Go-MUON SVD`, `Lean5`, and `Lion + RowClip` from the symmetric 3-seed Nanda screening set.
   - **Fixed:** Matched `aux_lr=6e-3` and added all three missing mandatory Track 1A baselines (39 symmetric runs across `{101, 102, 103}`).
3. **Side-Stream Autograd Cleanup (`scripts/benchmark_timing.py`):**
   - Keeping references to `lg, ls` at the end of side-stream CUDAGraph warmup triggered PyTorch's `AccumulateGrad` stream-mismatch warning.
   - **Fixed:** Explicitly `del lg, ls` inside the warmup loop before returning to the default stream.

## Mathematical & Implementation Verification

- **Che (2026, Eqs. 17–22) Trace-Preserving Backward EMA (`kfac_pre_normalize_b=False`):** Verified scale-invariance of OAS $\lambda$, float64 trace preservation down to `1e-20` gradients (`test_go_muon_trace_preserving_che_ema_handles_tiny_gradients`), and post-EMA scale normalization prior to `eigh` (canceling identically inside Frobenius grafting).
- **AngularMuown Shrinkage & Warmup Isolation:** Verified `angular_radial_wd` override and `angular_warmup_radial` scaling (`test_angular_muown_radial_wd_override_and_radial_warmup`).
- **C-Muon Rescaling Isolation:** Verified `"frobenius_match"` matches `||u||_F` to `< 1e-5` and `"none"` applies pure sign masking without norm amplification.
- **Haar-Uniform Random Orthogonal Control (Mezzadri 2007):** Verified orthogonality and balanced diagonal sign distribution (`test_random_ortho_haar_correction_produces_orthogonal_balanced_signs`).
- **OpenAI Post-LN Block (`openai_postln`):** Verified exact forward equivalence to explicit post-LN + fixed sinusoidal positional encoding equations matching `openai/grok/transformer.py`.
- **Unordered-Pair Split & Reversal Hygiene:** Verified zero reversed pairs cross between train and test (`test_v2_unordered_split_has_zero_reversed_pair_leakage`) and non-commutative tasks reject `split_mode="unordered"`.
- **Atomic Periodic Crash-Recovery Snapshots:** Verified interrupted-and-resumed continuation matches uninterrupted trajectories to `< 1e-6` on CPU (`go_muon` with `pre_normalize_b=False`, `angular_muown`, `grokfast_ema`, minibatch) and `< 1e-5` on CUDA, with zero off-cadence evaluation distortion.
- **Paired Statistics (`src/fastgrok/stats.py`):** Verified exact paired Wilcoxon, Holm–Bonferroni, percentile/BCa bootstrap median-ratio CI, right-censored median withholding, conjunctive same-candidate $H_1$ gate, exact two-sided McNemar on both `retained_success` and `post_cross_collapse`, and cryptographic `init_weight_sha256` / `split_indices_sha256` enforcement.
- **Archive & Lock Gate Protection:** Confirmed frozen `results/stage*` directories remain untouched, confirmation seeds `{0..19}` remain 100% untouched, and `v2_s6_*` refuses to execute without `reports/v2-lock-manifest.json` on a clean git tree.

## Verdict
**Approved for Phase B (v2 Stage 4R Screening & Diagnostic Closure)** after final regression test confirmation and PR merge to `main`.
