| Origin | Method (Non-Abelian S_5 50% BS=960, H_5 Control + Track 2 Rigid Spherical, 15k+5k) | Seeds (`n`) | `T_f99` | `T_s99` | Median `T_s99` | Median `W_s99` | Collapses (seeds / steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ours** (`Cand A`: Go-MUON+PE5+Clip) | S5: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE | `101/102/103` (3) | `340 / 1,020 / 400` | `340 / 1,270 / 400` | **400** | **36.48 s** | `0/3` (0) |
| **Ours** (`Cand B`: AngularMuown+PE5) | S5: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE | `101/102/103` (3) | `580 / 430 / 550` | `580 / 430 / 550` | **550** | **25.84 s** | `0/3` (0) |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | S5: CandB-RunnerUp Unscaled C-Muon (PE5, lr=0.03, wd=0.25) + log1p-CE | `101/102/103` (3) | `1,470 / 1,850 / 1,650` | `1,470 / 1,850 / 10,300` | **1,850** | **71.48 s** | `0/3` (0) |
| Prior (`Jordan 2024 / Janati 2026`) | S5: Muon (PE5, lr=0.03, wd=0.10, aux=1e-3) + log1p-CE | `101/102/103` (3) | `2,250 / 2,400 / 2,200` | `2,250 / 2,400 / 2,200` | **2,250** | **80.06 s** | `0/3` (0) |
| Prior (`Volchkov & Rivlin 2026`) | S5: Lion + RowClip (c=1.0, lr=1e-3, wd=0.1, init=None) + log1p-CE | `101/102/103` (3) | `5,650 / 3,150 / 7,400` | `14,000 / 3,700 / 10,150` | **10,150** | **239.22 s** | `0/3` (0) |
| Control (Prior: `Yildirim 2026` Rigid Spherical) | S5 Control (Track 2 Rigid Spherical): AdamW (lr=1e-3, wd=0) + log1p-CE | `101/102/103` (3) | `3,350 / DNF / DNF` | `3,350 / DNF / DNF` | **DNF** | **DNF** | `0/3` (0) |
| Prior (`Power 2022 / Loshchilov 2019`) | S5: AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101/102/103` (3) | `4,650 / 5,250 / 6,000` | `DNF / DNF / DNF` | **DNF** | **DNF** | `3/3` (39) |
