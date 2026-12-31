| Task · train share · track | Setting | Seeds | Sustained steps | Budget + window | Restricted mean | Median seconds¹ | DNF | Runs with collapse |
|---|---|---|---|---:|---:|---:|---:|---:|
| mod_add_power · 50% · 1A | AdamW (lr=1e-3, wd=1.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW (lr=3e-3, wd=1.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW (lr=3e-3, wd=2.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW (lr=3e-3, wd=3.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW + RowClip (c=1.75, lr=1e-3, wd=1.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW + RowClip (c=1.75, lr=3e-3, wd=1.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW + RowClip (c=1.75, lr=3e-3, wd=2.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | Go-MUON (PE5, K=4, lr=0.02, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 1,770 / DNF / 160 | 6,000 + 5,000 | 2,643.3 | — | 1 | 1 |
| mod_add_power · 50% · 1A | Grokfast-EMA (a=0.98, l=2.0) + AdamW (lr=1e-3, wd=1.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | Lion (no-clip, lr=3e-4, wd=1.0) + log1p-CE | 101 | 3,650 | 6,000 + 5,000 | 3,650.0 | 70.59 | 0 | 0 |
| mod_add_power · 50% · 1A | Lion + RowClip (c=1.75, lr=1e-3, wd=0.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | Lion + RowClip (c=1.75, lr=1e-3, wd=0.1, init=None) + log1p-CE | 101 / 102 / 103 | 3,500 / DNF / 3,250 | 6,000 + 5,000 | 4,250.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | Lion + RowClip (c=2.0, lr=1e-3, wd=0.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | Muon (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 600 / 800 / 650 | 6,000 + 5,000 | 683.3 | 24.17 | 0 | 0 |
| mod_add_power · 50% · 1A | Muon (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | 101 | 1,630 | 6,000 + 5,000 | 1,630.0 | 67.64 | 0 | 0 |
| mod_add_power · 50% · 1A | Muon (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | 1,430 | 6,000 + 5,000 | 1,430.0 | 55.74 | 0 | 0 |
| mod_add_power · 50% · 1A | Muon (PE5, lr=0.10, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | OrthoGrad + AdamW (lr=3e-3, wd=0) + log1p-CE | 101 | 3,300 | 6,000 + 5,000 | 3,300.0 | 101.86 | 0 | 1 |
| mod_add_power · 50% · 1A | SOAP (lr=1e-3, wd=1.0, aux_wd=1.0) + log1p-CE | 101 | 5,350 | 6,000 + 5,000 | 5,350.0 | 580.85 | 0 | 1 |
| mod_add_power · 50% · 1A | SOAP (lr=3e-3, wd=1.0, aux_wd=1.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | CandA: Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | 101 / 102 / 103 | 150 / 680 / 160 | 6,000 + 5,000 | 330.0 | 24.01 | 0 | 0 |
| mod_add_power · 50% · 1A | CandB: AngularMuown (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 | 1,380 | 6,000 + 5,000 | 1,380.0 | 64.56 | 0 | 0 |
| mod_add_power · 50% · 1A | CandB: AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 260 / 250 / 280 | 6,000 + 5,000 | 263.3 | 11.56 | 0 | 0 |
| mod_add_power · 50% · 1A | CandB: AngularMuown (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | 101 | 270 | 6,000 + 5,000 | 270.0 | 14.91 | 0 | 0 |
| mod_add_power · 50% · 1A | CandB: AngularMuown (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 270 / 250 / 290 | 6,000 + 5,000 | 270.0 | 12.80 | 0 | 0 |
| mod_add_power · 50% · 1A | CandB: AngularMuown (PE5, lr=0.10, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | 310 | 6,000 + 5,000 | 310.0 | 15.61 | 0 | 0 |
| mod_add_power · 50% · 1A | CandB: AngularMuown (PE5, lr=0.10, wd=0.50, aux=4e-3, Nanda transfer) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | Candidate B alternative: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 | 1,700 | 6,000 + 5,000 | 1,700.0 | 78.04 | 0 | 0 |
| mod_add_power · 50% · 1A | Candidate B alternative: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.03, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 890 / 1,030 / 1,480 | 6,000 + 5,000 | 1,133.3 | 42.20 | 0 | 0 |
| mod_add_power · 50% · 1A | Candidate B alternative: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | 101 | 2,750 | 6,000 + 5,000 | 2,750.0 | 114.40 | 0 | 0 |
| mod_add_power · 50% · 1A | Candidate B alternative: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | 2,000 | 6,000 + 5,000 | 2,000.0 | 90.89 | 0 | 0 |
| mod_add_power · 50% · 1A | AdamW (lr=1e-3, wd=0.1) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | AdamW (lr=1e-3, wd=0.3) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW (lr=1e-3, wd=0.5) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW (lr=3e-4, wd=0.5) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | Muon (PE5, lr=0.02, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 | 630 | 6,000 + 5,000 | 630.0 | 22.70 | 0 | 0 |
| mod_add_power · 50% · 1A | Muon (PE5, lr=0.03, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | 1,440 | 6,000 + 5,000 | 1,440.0 | 57.32 | 0 | 0 |

¹ Seconds to the qualifying start are summarized only for groups in which every run qualified. DNF means no recorded sustained crossing within budget. Restricted means count such runs at the search deadline. Repeated settings on one seed do not give independent samples.
