| Origin | Method (Power 2L p=97 30% BS=512, Track 1A, 10k+5k — Partial n=2/3 Paused) | Seeds (`n`) | `T_f99` | `T_s99` | Median `T_s99` | Median `W_s99` | Collapses (seeds / steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ours** (`Cand B`: AngularMuown+PE5) | Power2L 30% BS=512: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE | `101/102` (2) | `750 / 630` | `1,520 / 1,130` | **1,325** | **56.87 s** | `0/2` (0) |
| **Ours** (`Cand A`: Go-MUON+PE5+Clip) | Power2L 30% BS=512: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE | `101/102` (2) | `480 / 440` | `5,150 / 4,100` | **4,625** | **393.49 s** | `1/2` (4) |
| Prior (`Volchkov & Rivlin 2026`) | Power2L 30% BS=512: Lion + RowClip (c=1.75, lr=1e-3, wd=0.1, init=None) + log1p-CE | `101/102` (2) | `6,400 / 7,050` | `9,100 / DNF` | **DNF** | **DNF** | `0/2` (0) |
| Prior (`Jordan 2024 / Janati 2026`) | Power2L 30% BS=512: Muon (PE5, lr=0.03, wd=0.10, aux=1e-3) + log1p-CE | `101/102` (2) | `1,510 / 1,890` | `4,950 / DNF` | **DNF** | **DNF** | `0/2` (0) |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | Power2L 30% BS=512: CandB-RunnerUp Unscaled C-Muon (PE5, lr=0.03, wd=0.25) + log1p-CE | `101/102` (2) | `1,280 / 1,170` | `DNF / DNF` | **DNF** | **DNF** | `1/2` (1) |
| Prior (`Power 2022 / Loshchilov 2019`) | Power2L 30% BS=512: AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101/102/103` (3) | `3,650 / 3,700 / 3,600` | `DNF / DNF / DNF` | **DNF** | **DNF** | `3/3` (21) |
