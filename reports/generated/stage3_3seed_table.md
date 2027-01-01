| Rank ↓ | Origin | Method (prior `log1p`-CE unless noted) · our Nanda-style 1L `p=113` 30%, `10k+5k` | Steps by seed ↓ | Median steps ↓ | Mean steps ↓ | Median seconds ↓ | Seeds with collapse ↓ | Median `N_eff` / `cfam` (diagnostics) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Our recipe** · Hübler et al.’s optimizer + prior methods | Selected B: AngularMuown (PE5, lr=0.10, wd=0.50, no-clip) | `460 / 450 / 400` | **450** | 436.7 | **14.29 s** | `0/3` | `2.6` / `98.9%` |
| 2 | **Our recipe** · Hübler et al.’s optimizer + prior methods | CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.35, no-clip) | `470 / 630 / 480` | **480** | 526.7 | **14.83 s** | `0/3` | `1.9` / `99.0%` |
| 3 | **Our variant** · Liang et al.’s optimizer + prior methods | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50, no-clip) | `600 / 1,050 / 580` | **600** | 743.3 | **18.07 s** | `0/3` | `6.7` / `88.3%` |
| 4 | **Our recipe** · Hübler et al.’s optimizer + prior methods | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.50, no-clip) | `650 / 990 / 480` | **650** | 706.7 | **19.46 s** | `0/3` | `3.0` / `99.2%` |
| 5 | **Our recipe** · Hübler et al.’s optimizer + prior methods | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, no-clip) | `1,200 / 810 / 800` | **810** | 936.7 | **24.07 s** | `0/3` | `1.9` / `99.0%` |
| 6 | **Our variant** · Liang et al.’s optimizer + prior methods | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, no-clip) | `810 / 790 / 1,480` | **810** | 1,026.7 | **24.49 s** | `0/3` | `7.8` / `96.0%` |
| 7 | **Our variant** · Liang et al.’s optimizer + prior methods | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25) + RowClip c=4 | `880 / 920 / 990` | **920** | 930.0 | **26.38 s** | `0/3` | `6.2` / `96.0%` |
| 8 | **Our variant** · Liang et al.’s optimizer + prior methods | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50) + RowClip c=4 | `1,030 / 650 / 1,180` | **1,030** | 953.3 | **30.58 s** | `0/3` | `7.2` / `83.8%` |
| 9 | **Prior baseline** · Jordan et al. | Selected baseline: Muon (PE5, lr=0.10, wd=0.50, no-clip) | `1,190 / 1,680 / 910` | **1,190** | 1,260.0 | **31.99 s** | `0/3` | `55.9` / `40.2%` |
| 10 | **Prior baseline** · Vyas et al. | Baseline: SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) | `1,200 / 1,070 / 1,230` | **1,200** | 1,166.7 | **65.88 s** | `0/3` | `5.0` / `84.9%` |
| 11 | **Prior baseline** · Jordan et al. | Baseline: Muon (PE5, lr=0.06, wd=0.50, no-clip) | `1,440 / 1,890 / 1,200` | **1,440** | 1,510.0 | **38.17 s** | `0/3` | `55.8` / `39.6%` |
| 12 | **Our recipe** · Che’s optimizer + prior methods | Selected A: Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip c=4 | `1,200 / 1,440 / 2,200` | **1,440** | 1,613.3 | **75.90 s** | `0/3` | `55.1` / `52.0%` |
| 13 | **Prior baseline** · Jordan et al. | Baseline: Muon (PE5, lr=0.06, wd=0.25, no-clip) | `1,440 / 2,100 / 1,370` | **1,440** | 1,636.7 | **35.55 s** | `0/3` | `55.9` / `58.2%` |
| 14 | **Our recipe** · Che’s optimizer + prior methods | CandA Alt: Go-MUON (PE5, K=4, lr=0.04, wd=0.20, no-clip) | `1,030 / 1,520 / 1,590` | **1,520** | 1,380.0 | **76.84 s** | `0/3` | `54.8` / `55.0%` |
| 15 | **Our control** · prior optimizer by Jordan et al. | Precision control: Muon (PE5, lr=0.04, wd=0.2) + CE on float64-cast logits | `2,050 / 2,600 / 2,200` | **2,200** | 2,283.3 | **58.69 s** | `0/3` | `47.0` / `—` |
| 16 | **Our control** · prior optimizer by Jordan et al. | Precision control: Muon (PE5, lr=0.04, wd=0.2) + log1p-CE | `2,200 / 3,050 / 2,150` | **2,200** | 2,466.7 | **62.22 s** | `0/3` | `48.3` / `—` |
| 17 | **Prior baseline** · Loshchilov and Hutter | Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0) | `3,900 / 2,800 / 2,350` | **2,800** | 3,016.7 | **36.03 s** | `0/3` | `2.1` / `99.9%` |
| 18 | **Prior baseline** · Loshchilov and Hutter | Baseline: AdamW (lr=3e-3, wd=2.0) | `9,650 / 2,850 / DNF` | **9,650** | unresolved | **unresolved** | `2/3` | `2.2` / `99.7%` |
| 19 | **Prior baseline** · Loshchilov and Hutter | Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0) | `2,450 / DNF / DNF` | **DNF** | unresolved | **unresolved** | `2/3` | `1.4` / `—` |
| 20 | **Prior baseline** · Loshchilov and Hutter | Baseline: AdamW (lr=3e-3, wd=3.0) | `3,100 / DNF / DNF` | **DNF** | unresolved | **unresolved** | `2/3` | `1.6` / `—` |

Fewer steps (`T_s99`) and seconds (`W_s99`) to sustained 99% accuracy are better. Steps are shown for seeds 101 / 102 / 103. We rank by median steps, then seeds with a collapse, mean steps and median seconds. DNF means no qualifying interval within budget. Non-finishers rank at budget + 1. The mean step and median time require all three observations.

**No preferred direction.** `N_eff` is the effective number of Fourier modes based on uncentered power. `cfam` measures the class-centered share of power in the addition family. A dash means at least one seed lacks that measurement.
