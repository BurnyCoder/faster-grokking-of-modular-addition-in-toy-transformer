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

---

## 3. `v2_s4r_power` — Symmetric 3-Seed Upstream `grokfast` 2-Layer Screening (`60/60` Complete)

**Setup:** Upstream `grokfast` 2-layer block (`LN(x) + A(LN(x))`, `nn.MultiheadAttention` init, $p=97$, 422,784 params), full-budget every-step post-update training monitor, deterministic CUDA (`CUBLAS_WORKSPACE_CONFIG=:4096:8`), RTX 5070 Laptop GPU (`168–642 MiB` peak VRAM, \$0.00 cost). Includes auto-resumed Run `[36/60]` (`V2-S4R-P2L30_base_adamw_lr1e3_wd10_s101`) recovered seamlessly from its periodic atomic `.resume.pt` snapshot after a server restart.  
**Cryptographic Pairing Verified:** Every `(regime, seed)` group certified a single unique `(init_weight_sha256, split_indices_sha256)`:
- `P2L50` & `P2L50FB`: `101` (`52560f7d05 / 78b67a0ec5`), `102` (`3fb7ef3d86 / b752d96d7d`), `103` (`634cda6769 / 63efe02489`)
- `P2L30`: `101` (`52560f7d05 / 6d1682f308`), `102` (`3fb7ef3d86 / ba1eaa329f`), `103` (`634cda6769 / 415bc866ab`)

### 3A. `P2L50` (`50%` split, `BS=512`, `6,000 + 5,000 = 11,000` steps)

| Configuration | `T_f99` (101/102/103) ↓ | `T_s99` (101/102/103) ↓ | Med `T_s99` ↓ | Med `W_s99` / `W_ver99` ↓ | Low Evals (`<95%`) ↓ | Collapse Runs ↓ | Collapse Probe Acc ↑ |
|---|---|---|---:|---:|---|---:|---|
| **AngularMuown (no-clip)** | `220 / 270 / 290` | `240 / 270 / 1520` | **270** | `19.1s / 280.4s` | `4 / 17 / 195` | 3/3 | `1.00 / 1.00 / 0.99` |
| **AngularMuown + RowClip(1.75)** | `220 / 270 / 290` | `240 / 270 / 1520` | **270** | `13.3s / 287.9s` | `4 / 17 / 195` | 3/3 | `1.00 / 1.00 / 0.99` |
| **Muon (PE5, lr=0.06, wd=0.10)** | `380 / 410 / 1240` | `620 / 960 / 2600` | **960** | `35.9s / 252.3s` | **`0 / 0 / 0`** | **0/3** | `—` |
| Muon (PE5, lr=0.03, wd=0.10) | `720 / 620 / 790` | `2950 / DNF / 2650` | 2,950 | `—` | `0 / 0 / 0` | 0/3 | `—` |
| C-Muon (PE5, lr=0.03, wd=0.10) | `460 / 710 / 620` | `DNF / DNF / DNF` | DNF | `—` | `0 / 0 / 0` | 0/3 | `—` |
| Lion + RowClip(1.75) (lr=1e-3, wd=0) | `1570 / 2400 / 3150` | `DNF / DNF / DNF` | DNF | `—` | `0 / 0 / 0` | 0/3 | `—` |
| Go-MUON (PE5, lr=0.04, wd=0.25) + Clip | `150 / 150 / 160` | `DNF / DNF / DNF` | DNF | `—` | `36 / 53 / 350` | 3/3 | `1.00 / 1.00 / 1.00` |
| Go-MUON (PE5, lr=0.04, wd=0.25, no-clip) | `150 / 150 / 160` | `DNF / DNF / DNF` | DNF | `—` | `23 / 53 / 363` | 3/3 | `0.98 / 0.99 / 1.00` |
| SOAP (lr=3e-3, wd=1.0) | `290 / 290 / 260` | `DNF / DNF / DNF` | DNF | `—` | `873 / 884 / 700` | 3/3 | `0.99 / 0.99 / 1.00` |
| AdamW (lr=1e-3, wd=1.0) | `1130 / 1330 / 1250` | `DNF / DNF / DNF` | DNF | `—` | `561 / 404 / 502` | 3/3 | `0.99 / 0.99 / 0.99` |

### 3B. `P2L30` (`30%` split, `BS=512`, `10,000 + 5,000 = 15,000` steps)

| Configuration | `T_f99` (101/102/103) ↓ | `T_s99` (101/102/103) ↓ | Med `T_s99` ↓ | Med `W_s99` / `W_ver99` ↓ | Low Evals (`<95%`) ↓ | Collapse Runs ↓ | Collapse Probe Acc ↑ |
|---|---|---|---:|---:|---|---:|---|
| **AngularMuown (no-clip)** | `670 / 850 / 690` | `740 / 850 / 760` | **760** | `45.0s / 323.2s` | `62 / 60 / 76` | 3/3 | `1.00 / 0.98 / 1.00` |
| **AngularMuown + RowClip(1.75)** | `670 / 850 / 690` | `740 / 850 / 760` | **760** | `43.7s / 305.5s` | `62 / 60 / 76` | 3/3 | `1.00 / 0.98 / 1.00` |
| Muon (PE5, lr=0.03, wd=0.10) | `1700 / 2350 / 5550` | `3550 / 4750 / DNF` | 4,750 | `—` | **`0 / 0 / 0`** | **0/3** | `—` |
| Lion + RowClip(1.75) | `7400 / 7200 / 6950` | `DNF / DNF / DNF` | DNF | `—` | `0 / 0 / 0` | 0/3 | `—` |
| Go-MUON (PE5, lr=0.04) + Clip | `520 / 500 / 490` | `DNF / DNF / DNF` | DNF | `—` | `401 / 347 / 382` | 3/3 | `1.00 / 1.00 / 1.00` |
| AdamW (lr=1e-3, wd=1.0) | `2900 / 2950 / 2900` | `DNF / DNF / DNF` | DNF | `—` | `486 / 500 / 736` | 3/3 | `1.00 / 1.00 / 1.00` |

### 3C. `P2L50FB` (`50%` split, `Full-Batch`, `6,000 + 5,000 = 11,000` steps)

| Configuration | `T_f99` (101/102/103) ↓ | `T_s99` (101/102/103) ↓ | Med `T_s99` ↓ | Med `W_s99` / `W_ver99` ↓ | Low Evals (`<95%`) ↓ | Collapse Runs ↓ | Collapse Probe Acc ↑ |
|---|---|---|---:|---:|---|---:|---|
| **AngularMuown (no-clip)** | `290 / 550 / 320` | `310 / 900 / 320` | **320** | `21.5s / 342.1s` | `23 / 276 / 129` | 3/3 | `0.99 / 1.00 / 1.00` |
| Muon (PE5, lr=0.03, wd=0.10) | `660 / 970 / 660` | `DNF / 1500 / 1500` | 1,500 | `—` | `91 / 268 / 67` | 3/3 | `0.83 / 0.98 / 0.97` |
| Go-MUON (PE5, lr=0.04) + Clip | `260 / 240 / 250` | `DNF / DNF / DNF` | DNF | `—` | `121 / 123 / 111` | 3/3 | `0.99 / 1.00 / 0.99` |
| AdamW (lr=1e-3, wd=1.0) | `1150 / 1450 / 1500` | `DNF / DNF / DNF` | DNF | `—` | `389 / 321 / 350` | 3/3 | `0.99 / 0.99 / 0.99` |

---

## 4. `v2_s4r_noncomm` — Non-Abelian $S_5$ & Order-Sensitive Modular Division (`36/36` Complete, 11h 45m)

**Setup:** Upstream `grokfast` 2-layer block, deterministic CUDA, frozen v2 full-budget every-step monitor (`101–103`).  
**Cryptographic Pairing Verified:** Every `(task, seed)` shared 1 unique `(init_weight_sha256, split_indices_sha256)`:
- `S5`: `101` (`84f2d40ae9 / aca7080fc3`), `102` (`a23854666b / ee8a1d0422`), `103` (`b70b7bbc5c / f55201d53f`)
- `MODDIV`: `101` (`52560f7d05 / f6f86ebe28`), `102` (`3fb7ef3d86 / 094044cece`), `103` (`634cda6769 / 2e43ed448a`)

### 4A. $S_5$ Permutation Composition (`50%`, `BS=960`, `15,000 + 5,000 = 20,000` steps)

| Configuration | `T_f99` (101/102/103) ↓ | `T_s99` (101/102/103) ↓ | Med `T_s99` ↓ | Med `W_s99` / `W_ver99` ↓ | Low Evals (`<95%`) ↓ | Collapse Runs ↓ | Collapse Probe Acc ↑ |
|---|---|---|---:|---:|---|---:|---|
| **AngularMuown (PE5, lr=0.06, wd=0.10)** | `470 / 680 / 770` | `470 / 700 / 770` | **700** | **`39.8s / 322.9s`** | `0 / 52 / 0` | **1/3** | `— / 0.99 / —` |
| **Muon (PE5, lr=0.03, wd=0.10)** | `2450 / 1830 / 2100` | `6700 / 1860 / 2300` | 2,300 | `113.1s / 353.3s` | `4 / 0 / 5` | 2/3 | `1.00 / — / 0.99` |
| Go-MUON (PE5, lr=0.04, wd=0.25) + Clip | `530 / 440 / 790` | `DNF / DNF / DNF` | DNF | `—` | `179 / 186 / 137` | 3/3 | `1.00 / 1.00 / 0.99` |
| AdamW (lr=1e-3, wd=1.0) | `3600 / 3750 / 3750` | `DNF / DNF / DNF` | DNF | `—` | `1372 / 1597 / 1444` | 3/3 | `1.00 / 1.00 / 1.00` |
| AdamW (lr=3e-3, wd=1.0) | `1480 / 2900 / 1550` | `DNF / DNF / DNF` | DNF | `—` | `4389 / 6079 / 7512` | 3/3 | `1.00 / 1.00 / 1.00` |
| AdamW (lr=1e-3, wd=3.0) | `DNF / DNF / DNF` | `DNF / DNF / DNF` | DNF | `—` | `0 / 0 / 0` *(never mem)* | 0/3 | `—` |

### 4B. Modular Division mod 97 (`50%`, `BS=512`, `10,000 + 5,000 = 15,000` steps)

| Configuration | `T_f99` (101/102/103) ↓ | `T_s99` (101/102/103) ↓ | Med `T_s99` ↓ | Med `W_s99` / `W_ver99` ↓ | Low Evals (`<95%`) ↓ | Collapse Runs ↓ | Collapse Probe Acc ↑ |
|---|---|---|---:|---:|---|---:|---|
| **AngularMuown (PE5, lr=0.06, wd=0.10)** | `310 / 400 / 460` | `DNF / 400 / 460` | **460** *(2/3)* | `—` | `75 / 242 / 95` | 3/3 | `1.00 / 1.00 / 1.00` |
| **Muon (PE5, lr=0.03, wd=0.10)** | `590 / 810 / 720` | `590 / 970 / 1160` | **970** *(3/3)* | **`45.5s / 280.5s`** | **`0 / 0 / 0`** | **0/3** | `—` |
| Go-MUON (PE5, lr=0.04, wd=0.25) + Clip | `180 / 190 / 190` | `DNF / DNF / DNF` | DNF | `—` | `256 / 117 / 125` | 3/3 | `1.00 / 1.00 / 0.98` |
| AdamW (lr=1e-3, wd=1.0) | `1780 / 2100 / 1980` | `DNF / DNF / DNF` | DNF | `—` | `802 / 577 / 635` | 3/3 | `1.00 / 1.00 / 1.00` |
| AdamW (lr=3e-3, wd=1.0) | `650 / 590 / 740` | `DNF / DNF / DNF` | DNF | `—` | `1266 / 1807 / 2610` | 3/3 | `0.99 / 0.95 / 0.99` |
| AdamW (lr=1e-3, wd=3.0) | `DNF / DNF / DNF` | `DNF / DNF / DNF` | DNF | `—` | `0 / 0 / 0` *(never mem)* | 0/3 | `—` |



