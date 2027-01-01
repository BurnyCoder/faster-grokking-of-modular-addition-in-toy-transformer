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

---

## 2. `v2_s4r_nanda` — Symmetric 3-Seed Nanda 1L Re-Screening (`39/39` Complete, 7h 36m)

**Setup:** Nanda 1L ($p=113$, 30% ordered split, full-batch), `10,000` search + `5,000` stability horizon (`15,000` full-budget updates, zero early stopping), frozen v2 every-update post-update training monitor, deterministic CUDA (`deterministic_algorithms=True`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`), RTX 5070 Laptop GPU (`369–382 MiB` peak VRAM, \$0.00 cost).  
**Cryptographic Pairing Verified:** All 13 configurations shared exact identical `(init_weight_sha256, split_indices_sha256)` within every seed:
- Seed `101`: `831d3367c8b1` / `5cdc84bf1fdb`
- Seed `102`: `fbb22e0c7f2f` / `4fcb3ae97dc9`
- Seed `103`: `c9b87169c409` / `bb4f7eced291`

| Configuration | Pool / Role | `T_s99` (101 / 102 / 103) ↓ | Median `T_s99` ↓ | Med `W_s99` ↓ | Med `W_ver99` ↓ | Med `E2E_ver99` ↓ | Low Evals (`<95%`) ↓ | Collapsed Runs ↓ |
|---|---|---|---:|---:|---:|---:|---|---:|
| **AngularMuown (PE5, lr=0.10, wd=0.50, no-clip)** | Cand B pool | `640 / 710 / 500` | **640** | 19.9s | 172.7s | 210.6s | `0 / 0 / 0` | 0/3 |
| **AngularMuown (PE5, lr=0.10, wd=0.50) + RowClip(4.0)** | Cand B pool | `640 / 710 / 500` | **640** | 20.4s | 177.7s | 214.8s | `0 / 0 / 0` | 0/3 |
| **C-Muon (PE5, lr=0.06, wd=0.50, active_frac)** | Cand B pool | `610 / 650 / 750` | **650** | **18.8s** | 165.4s | 205.7s | `0 / 0 / 0` | 0/3 |
| SOAP (lr=6e-3, aux=6e-3, wd=3.0) | Baseline | `1090 / 1060 / 1140` | 1,090 | 61.6s | 343.4s | 384.1s | `43 / 35 / 34` | **3/3** |
| **SOAP (lr=3e-3, aux=3e-3, wd=3.0)** | Baseline | `1210 / 1100 / 1090` | **1,100** | 65.0s | 350.0s | 391.1s | `0 / 0 / 0` | 0/3 |
| **Muon (PE5, lr=0.10, wd=0.50)** | Baseline | `1110 / 1760 / 950` | **1,110** | 29.4s | **161.6s** | **202.7s** | `0 / 0 / 0` | 0/3 |
| Go-MUON (PE5, lr=0.04, wd=0.25, no-clip) | Cand A ctrl | `980 / 1450 / 1370` | 1,370 | 77.6s | 355.2s | 398.7s | `0 / 0 / 31` | 1/3 |
| **Go-MUON (PE5, lr=0.04, wd=0.25) + RowClip(4.0)** | Cand A | `1130 / 1490 / 1420` | 1,420 | 81.9s | 365.7s | 413.0s | `0 / 0 / 0` | 0/3 |
| Go-MUON (Exact SVD, lr=0.04, wd=0.25, no-clip) | Baseline | `5650 / 2150 / 1900` | 2,150 | 204.3s | 675.5s | 723.7s | `0 / 0 / 0` | 0/3 |
| Lean5 (NS5 unit scale, lr=0.04, wd=0.20) | Baseline | `2950 / 3950 / 2300` | 2,950 | 79.0s | 211.5s | 262.2s | `0 / 0 / 0` | 0/3 |
| AdamW (lr=2e-3, wd=3.0) | Baseline | `8100 / 3550 / 3150` | 3,550 | 62.5s | 152.9s | 212.6s | `0 / 0 / 25` | 1/3 |
| AdamW + RowClip(4.0) (lr=3e-3, wd=2.0) | Baseline | `DNF / 2750 / DNF` | DNF | — | — | — | `25 / 0 / 34` | 2/3 |
| Lion + RowClip(4.0) (lr=1e-3, wd=1.0) | Baseline | `DNF / DNF / DNF` | DNF | — | — | — | `0 / 0 / 0` | 0/3 |

**Summary:** Under symmetric v2 screening, `AngularMuown` (`640` median steps, `0/3` collapses) and `C-Muon` (`650` median steps, `0/3` collapses) both cut steps by ~42% vs. the fastest stable baselines (`SOAP lr=3e-3` at `1,100` steps and `Muon PE5` at `1,110` steps), while `Muon` holds the fastest verification clock (`161.6s` training / `202.7s` E2E) closely followed by `C-Muon` (`165.4s` / `205.7s`) and `AngularMuown` (`172.7s` / `210.6s`).

