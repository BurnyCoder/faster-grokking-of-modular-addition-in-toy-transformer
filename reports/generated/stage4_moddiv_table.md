| Task · train share · track | Setting | Seeds | Sustained steps | Budget + window | Restricted mean | Median seconds¹ | DNF | Runs with collapse |
|---|---|---|---|---:|---:|---:|---:|---:|
| mod_div_power · 50% · control | Mod-Div p=97: AdamW (lr=1e-3, wd=1.0) + log1p-CE | 101 / 102 / 103 | 3,050 / DNF / DNF | 10,000 + 5,000 | 7,683.3 | — | 2 | 3 |
| mod_div_power · 50% · control | Mod-Div p=97: Lion + RowClip (c=1.75, lr=1e-3, wd=0.1, init=None) + log1p-CE | 101 / 102 / 103 | 6,000 / 3,600 / 6,500 | 10,000 + 5,000 | 5,366.7 | 125.26 | 0 | 0 |
| mod_div_power · 50% · control | Mod-Div p=97: Muon (PE5, lr=0.03, wd=0.10, aux=1e-3) + log1p-CE | 101 / 102 / 103 | 600 / 900 / 760 | 10,000 + 5,000 | 753.3 | 26.81 | 0 | 0 |
| mod_div_power · 50% · control | Mod-Div p=97: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE | 101 / 102 / 103 | 170 / 1,650 / 190 | 10,000 + 5,000 | 670.0 | 16.82 | 0 | 0 |
| mod_div_power · 50% · control | Mod-Div p=97: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE | 101 / 102 / 103 | 370 / 380 / 380 | 10,000 + 5,000 | 376.7 | 16.86 | 0 | 0 |
| mod_div_power · 50% · control | Mod-Div p=97: Candidate B alternative C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.03, wd=0.25) + log1p-CE | 101 / 102 / 103 | 500 / DNF / DNF | 10,000 + 5,000 | 6,833.3 | — | 2 | 1 |

¹ Seconds to the qualifying start are summarized only for groups in which every run qualified. DNF means no recorded sustained crossing within budget. Restricted means count such runs at the search deadline. Repeated settings on one seed do not give independent samples.
