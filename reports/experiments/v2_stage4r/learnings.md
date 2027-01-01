# Campaign v2 · Stage 4R Learnings

## Learning 1 (`v2_s4r_diag`): Default CUDA Nondeterminism Bifurcates `stock_ce` Collapse Outcomes

- **What we tested:** Re-ran `Go-MUON SVD + stock_ce` on seed `101` 3 times with default CUDA and 2 times with `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8`, keeping initial weights (`831d3367c8`) and splits (`5cdc84bf1f`) cryptographically identical.
- **What we discovered:** Default CUDA runs already diverged by `~6e-5` in training loss at step `10` (due to nondeterministic GPU atomic reductions in embedding/attention backward), and on the numerically unstable `stock_ce` manifold (`tr_loss ~ 1e-7`), 1 of 3 identical runs flipped from `DNF (50 low evals, 3 collapse episodes)` to `T_s99 = 910 (0 collapses)`. Under `deterministic_algorithms=True`, both repeats were **100% bitwise identical across all 10,000 steps**.
- **Action taken:** Documented this exact causal explanation for the historical `S2-02` vs `S3-00` discrepancy, verified deterministic CUDA compatibility across Campaign v2 models/optimizers, and retained the full non-truncating v2 monitoring budget (which also exposed late post-grokking collapses at step `7,500`, past where v1 early-stopped).
