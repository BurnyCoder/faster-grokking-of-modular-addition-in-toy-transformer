| Origin | Method (Mod-Div p=97 50% BS=512, H_5 Non-Commutative Control, 10k+5k) | Seeds (`n`) | `T_f99` | `T_s99` | Median `T_s99` | Median `W_s99` | Collapses (seeds / steps) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ours** (`Cand A`: Go-MUON+PE5+Clip) | Mod-Div p=97: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE | `101/102/103` (3) | `170 / 190 / 190` | `170 / 1,650 / 190` | **190** | **16.82 s** | `0/3` (0) |
| **Ours** (`Cand B`: AngularMuown+PE5) | Mod-Div p=97: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE | `101/102/103` (3) | `370 / 380 / 380` | `370 / 380 / 380` | **380** | **16.86 s** | `0/3` (0) |
| Prior (`Jordan 2024 / Janati 2026`) | Mod-Div p=97: Muon (PE5, lr=0.03, wd=0.10, aux=1e-3) + log1p-CE | `101/102/103` (3) | `600 / 880 / 760` | `600 / 900 / 760` | **760** | **26.81 s** | `0/3` (0) |
| Prior (`Volchkov & Rivlin 2026`) | Mod-Div p=97: Lion + RowClip (c=1.75, lr=1e-3, wd=0.1, init=None) + log1p-CE | `101/102/103` (3) | `1,930 / 1,630 / 1,940` | `6,000 / 3,600 / 6,500` | **6,000** | **125.26 s** | `0/3` (0) |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | Mod-Div p=97: CandB-RunnerUp Unscaled C-Muon (PE5, lr=0.03, wd=0.25) + log1p-CE | `101/102/103` (3) | `500 / 640 / 520` | `500 / DNF / DNF` | **DNF** | **DNF** | `1/3` (2) |
| Prior (`Power 2022 / Loshchilov 2019`) | Mod-Div p=97: AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101/102/103` (3) | `1,700 / 1,370 / 2,100` | `3,050 / DNF / DNF` | **DNF** | **DNF** | `3/3` (29) |
