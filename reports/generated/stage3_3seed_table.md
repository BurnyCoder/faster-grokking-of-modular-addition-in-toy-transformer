| Rank | Origin | Method (`log1p`-CE unless noted; Nanda 1L `p=113` 30%, `10k+5k`) | `s101 / s102 / s103` `T_s99` | Median `T_s99` | Mean `T_s99` | Median `W_s99` | Collapsed Seeds | Median `N_eff` / `cfam` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Ours** (`Cand B`: AngularMuown+PE5+log1p) | Selected B: AngularMuown (PE5, lr=0.10, wd=0.50, no-clip) | `460 / 450 / 400` | **450** | 436.7 | **14.29 s** | `0/3` | `2.6` / `98.9%` |
| 2 | **Ours** (`Cand B` pool: AngularMuown+PE5) | CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.35, no-clip) | `470 / 630 / 480` | **480** | 526.7 | **14.83 s** | `0/3` | `1.9` / `99.0%` |
| 3 | **Ours** (`Cand B` pool: C-Muon+PE5) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50, no-clip) | `600 / 1,050 / 580` | **600** | 743.3 | **18.07 s** | `0/3` | `6.7` / `88.3%` |
| 4 | **Ours** (`Cand B` pool: AngularMuown+PE5) | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.50, no-clip) | `650 / 990 / 480` | **650** | 706.7 | **19.46 s** | `0/3` | `3.0` / `99.2%` |
| 5 | **Ours** (`Cand B` pool: AngularMuown+PE5) | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, no-clip) | `1,200 / 810 / 800` | **810** | 936.7 | **24.07 s** | `0/3` | `1.9` / `99.0%` |
| 6 | **Ours** (`Cand B` pool: C-Muon+PE5) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, no-clip) | `810 / 790 / 1,480` | **810** | 1,026.7 | **24.49 s** | `0/3` | `7.8` / `96.0%` |
| 7 | **Ours** (`Cand B` pool: C-Muon+PE5) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25) + RowClip c=4 | `880 / 920 / 990` | **920** | 930.0 | **26.38 s** | `0/3` | `6.2` / `96.0%` |
| 8 | **Ours** (`Cand B` pool: C-Muon+PE5) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50) + RowClip c=4 | `1,030 / 650 / 1,180` | **1,030** | 953.3 | **30.58 s** | `0/3` | `7.2` / `83.8%` |
| 9 | Prior (`Jordan 2024 / Janati 2026`) | Selected baseline: Muon (PE5, lr=0.10, wd=0.50, no-clip) | `1,190 / 1,680 / 910` | **1,190** | 1,260.0 | **31.99 s** | `0/3` | `55.9` / `40.2%` |
| 10 | Prior (`Vyas 2024`) | Baseline: SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) | `1,200 / 1,070 / 1,230` | **1,200** | 1,166.7 | **65.88 s** | `0/3` | `5.0` / `84.9%` |
| 11 | Prior (`Jordan 2024 / Janati 2026`) | Baseline: Muon (PE5, lr=0.06, wd=0.50, no-clip) | `1,440 / 1,890 / 1,200` | **1,440** | 1,510.0 | **38.17 s** | `0/3` | `55.8` / `39.6%` |
| 12 | **Ours** (`Cand A`: Go-MUON+PE5+Clip+log1p) | Selected A: Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip c=4 | `1,200 / 1,440 / 2,200` | **1,440** | 1,613.3 | **75.90 s** | `0/3` | `55.1` / `52.0%` |
| 13 | Prior (`Jordan 2024 / Janati 2026`) | Baseline: Muon (PE5, lr=0.06, wd=0.25, no-clip) | `1,440 / 2,100 / 1,370` | **1,440** | 1,636.7 | **35.55 s** | `0/3` | `55.9` / `58.2%` |
| 14 | **Ours** (`Cand A` no-clip alt: Go-MUON+PE5) | CandA Alt: Go-MUON (PE5, K=4, lr=0.04, wd=0.20, no-clip) | `1,030 / 1,520 / 1,590` | **1,520** | 1,380.0 | **76.84 s** | `0/3` | `54.8` / `55.0%` |
| 15 | Control (loss precision) | Precision control: Muon (PE5, lr=0.04, wd=0.2) + CE on float64-cast logits | `2,050 / 2,600 / 2,200` | **2,200** | 2,283.3 | **58.69 s** | `0/3` | `47.0` / `—` |
| 16 | Control (loss precision) | Precision control: Muon (PE5, lr=0.04, wd=0.2) + log1p-CE | `2,200 / 3,050 / 2,150` | **2,200** | 2,466.7 | **62.22 s** | `0/3` | `48.3` / `—` |
| 17 | Prior (`AdamW + Volchkov & Rivlin 2026`) | Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0) | `3,900 / 2,800 / 2,350` | **2,800** | 3,016.7 | **36.03 s** | `0/3` | `2.1` / `99.9%` |
| 18 | AdamW (local settings) | Baseline: AdamW (lr=3e-3, wd=2.0) | `9,650 / 2,850 / DNF` | **9,650** | unresolved | **unresolved** | `2/3` | `2.2` / `99.7%` |
| 19 | Prior (`AdamW + Volchkov & Rivlin 2026`) | Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0) | `2,450 / DNF / DNF` | **DNF** | unresolved | **unresolved** | `2/3` | `1.4` / `—` |
| 20 | AdamW (local settings) | Baseline: AdamW (lr=3e-3, wd=3.0) | `3,100 / DNF / DNF` | **DNF** | unresolved | **unresolved** | `2/3` | `1.6` / `—` |

T_s99 is the start step of a sustained 99% interval. W_s99 is the recorded time to that step in seconds. DNF means no qualifying interval within budget. The order uses median step, number of seeds with a collapse, mean step and median training time. Non-finishers rank at budget + 1. The mean step and median time require all three observations. N_eff uses uncentered Fourier power. A dash for cfam means at least one seed lacks a class-centered addition-family power share.
