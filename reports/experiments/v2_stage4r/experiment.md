# Campaign v2 · Stage 4R Experiment Record (Diagnostic Closure & Symmetric Screening)

**Protocol:** [preregistration-v2.md](../../preregistration-v2.md) · **Run Matrix:** [runs-v2.md](../../runs-v2.md)  
**Namespace:** `results/v2/v2_s4r_*/` (strictly separated from the frozen v1 `results/stage1..4/` archive; confirmatory seeds `{0..19}` untouched).

---

## 1. `v2_s4r_diag` — Root Cause of Historical Seed-101 `Go-MUON SVD + stock_ce` Disagreement (`5/5` Complete)

**Question (from [2027-01-01 Independent Review](../../reviews/2027-01-01-independent.md#L64-L72) & [Visual Review](../../reviews/2027-01-01-visuals.md)):** Why did historical `S2-02_go_muon_svd_noclip_lr0.08_wd0.25_stockce_s101` qualify (`T_s99 = 510`) while same-seed repeat `S3-00_diag_go_muon_svd_stockce_centered_s101` missed sustained qualification (`DNF`) despite identical task, model, loss, optimizer, and seed settings?

**Controlled Test:** Five identical runs of `Go-MUON (Exact SVD, lr=0.08, wd=0.25, no-clip) + stock_ce` on Nanda 1L ($p=113$, 30% FB, seed `101`, `5,000 + 5,000 = 10,000` steps) under the frozen v2 monitor (`git_commit=5ee703f`), comparing 3 default CUDA replicates (`deterministic_algorithms=False`) against 2 deterministic CUDA replicates (`deterministic_algorithms=True`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`).

| Run ID | CUDA Mode | `init_weight_sha256` | `split_indices_sha256` | `T_tr99` | `T_f99` | `T_s99` | Low Evals (`<95%`) / Episodes | Min Post-99 | Final Test | E2E (s) | Outcome |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [default_rep1](../../../results/v2/v2_s4r_diag/V2-S4R-DIAG_go_muon_svd_stockce_default_rep1_s101.json) | Default | `831d3367c8` | `5cdc84bf1f` | 39 | 510 | DNF | 50 / 3 | 83.51% | 99.62% | 914.4 | `crossed_collapsed_dnf` |
| [default_rep2](../../../results/v2/v2_s4r_diag/V2-S4R-DIAG_go_muon_svd_stockce_default_rep2_s101.json) | Default | `831d3367c8` | `5cdc84bf1f` | 39 | 570 | DNF | 50 / 3 | 86.71% | 99.59% | 905.7 | `crossed_collapsed_dnf` |
| [default_rep3](../../../results/v2/v2_s4r_diag/V2-S4R-DIAG_go_muon_svd_stockce_default_rep3_s101.json) | Default | `831d3367c8` | `5cdc84bf1f` | 39 | 550 | **910** | **0 / 0** | 98.80% | 99.70% | 900.7 | `qualified_no_collapse` |
| [det_rep1](../../../results/v2/v2_s4r_diag/V2-S4R-DIAG_go_muon_svd_stockce_det_rep1_s101.json) | Deterministic | `831d3367c8` | `5cdc84bf1f` | 39 | 520 | DNF | 73 / 5 | 80.53% | 91.36% | 968.3 | `crossed_collapsed_dnf` |
| [det_rep2](../../../results/v2/v2_s4r_diag/V2-S4R-DIAG_go_muon_svd_stockce_det_rep2_s101.json) | Deterministic | `831d3367c8` | `5cdc84bf1f` | 39 | 520 | DNF | 73 / 5 | 80.53% | 91.36% | 985.9 | `crossed_collapsed_dnf` |

**Result & Causal Interpretation:**
1. **Bitwise-identical start certified:** All 5 runs shared the exact SHA-256 initial weights (`831d3367c8`) and split (`5cdc84bf1f`).
2. **Exact root cause identified:** Under default CUDA, backward reductions diverge in `train_loss_fp64` by `~6e-5` already by step `10`. Near the numerical edge of float32 `stock_ce` Softmax Collapse (`tr_loss ~ 1e-7`), that tiny nondeterministic drift bifurcates the trajectory between **0 collapses (`T_s99=910`)** and **50 low evaluations across 3 collapse episodes (`DNF`)** even inside the same Python process.
3. **Deterministic CUDA completely eliminates run-to-run drift:** `det_rep1` and `det_rep2` showed **zero** discrepancies across all 10,000 steps (`first_diff = None`), at ~7% wall-clock overhead (`968–986s` vs `901–914s`).
4. **Methodological takeaway:** Confirms the January 1 review's warning that single-seed `stock_ce` runs are unreliable, and empirically demonstrates why paired multi-seed evaluation ($N=20$) and explicit determinism hygiene are mandatory.
