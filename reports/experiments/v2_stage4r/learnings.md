# Campaign v2 · Stage 4R Learnings

## Learning 1 (`v2_s4r_diag`): Default CUDA Nondeterminism Bifurcates `stock_ce` Collapse Outcomes

- **What we tested:** Re-ran `Go-MUON SVD + stock_ce` on seed `101` 3 times with default CUDA and 2 times with `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8`, keeping initial weights (`831d3367c8`) and splits (`5cdc84bf1f`) cryptographically identical.
- **What we discovered:** Default CUDA runs already diverged by `~6e-5` in training loss at step `10` (due to nondeterministic GPU atomic reductions in embedding/attention backward), and on the numerically unstable `stock_ce` manifold (`tr_loss ~ 1e-7`), 1 of 3 identical runs flipped from `DNF (50 low evals, 3 collapse episodes)` to `T_s99 = 910 (0 collapses)`. Under `deterministic_algorithms=True`, both repeats were **100% bitwise identical across all 10,000 steps**.
- **Action taken:** Documented this exact causal explanation for the historical `S2-02` vs `S3-00` discrepancy, verified deterministic CUDA compatibility across Campaign v2 models/optimizers, and retained the full non-truncating v2 monitoring budget (which also exposed late post-grokking collapses at step `7,500`, past where v1 early-stopped).

## Learning 2 (`v2_s4r_nanda`): Full-Budget Monitoring Exposes Late Instability & Clarifies Clipping

- **Unrepeated `SOAP (lr=6e-3)` fails full-budget stability (`3/3` collapsed):** Removing v1's early stop revealed `43, 35, 34` post-crossing low evaluations across seeds `101–103` for `SOAP (lr=6e-3)`, whereas `SOAP (lr=3e-3)` held `0/3` collapses at median `1,100` steps (10 steps ahead of `Muon` at `1,110`, though `2.2×` slower in seconds).
- **`AngularMuown` ± `RowClip(4.0)` are trajectory-identical on Nanda 1L:** Both produced exact `[640, 710, 500]` steps (`0/3` collapses), confirming `RowClip(4.0)` never activates on Nanda 1L for `AngularMuown` and only adds ~5s overhead.
- **`Go-MUON` matched-WD clipping prevents late collapse:** At identical `wd=0.25`, removing `RowClip(4.0)` introduced `31` post-crossing collapse evaluations on seed `103` (`1/3` collapsed), whereas `RowClip(4.0)` maintained `0/3` collapses across all 15,000 steps.
- **`C-Muon` matches `AngularMuown` in steps and nearly matches `Muon` in verification time:** `C-Muon` (`650` median steps, `W_ver99 = 165.4s`, `0/3` collapses) vs `AngularMuown` (`640` steps, `W_ver99 = 172.7s`, `0/3` collapses) motivates Stage 5's `frobenius_match` vs `none` ablations before locking Candidate B.

