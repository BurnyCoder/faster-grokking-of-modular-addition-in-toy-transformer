| Task · train share · track | Setting | Seeds | Sustained steps | Budget + window | Restricted mean | Median seconds¹ | DNF | Runs with collapse |
|---|---|---|---|---:|---:|---:|---:|---:|
| s5_power · 50% · control | S5: AdamW (lr=1e-3, wd=1.0) + log1p-CE | 101 / 102 / 103 | DNF / DNF / DNF | 15,000 + 5,000 | 15,000.0 | — | 3 | 3 |
| s5_power · 50% · control | S5: Lion + RowClip (c=1.0, lr=1e-3, wd=0.1, init=None) + log1p-CE | 101 / 102 / 103 | 14,000 / 3,700 / 10,150 | 15,000 + 5,000 | 9,283.3 | 239.22 | 0 | 0 |
| s5_power · 50% · control | S5: Muon (PE5, lr=0.03, wd=0.10, aux=1e-3) + log1p-CE | 101 / 102 / 103 | 2,250 / 2,400 / 2,200 | 15,000 + 5,000 | 2,283.3 | 80.06 | 0 | 0 |
| s5_power · 50% · control | S5: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE | 101 / 102 / 103 | 340 / 1,270 / 400 | 15,000 + 5,000 | 670.0 | 36.48 | 0 | 0 |
| s5_power · 50% · control | S5: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE | 101 / 102 / 103 | 580 / 430 / 550 | 15,000 + 5,000 | 520.0 | 25.84 | 0 | 0 |
| s5_power · 50% · control | S5: Candidate B alternative C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.03, wd=0.25) + log1p-CE | 101 / 102 / 103 | 1,470 / 1,850 / 10,300 | 15,000 + 5,000 | 4,540.0 | 71.48 | 0 | 0 |
| s5_power · 50% · 2 | S5 Control (Track 2 Rigid Spherical): AdamW (lr=1e-3, wd=0) + log1p-CE | 101 / 102 / 103 | 3,350 / DNF / DNF | 15,000 + 5,000 | 11,116.7 | — | 2 | 0 |

¹ Seconds to the qualifying start are summarized only for groups in which every run qualified. DNF means no recorded sustained crossing within budget. Restricted means count such runs at the search deadline. Repeated settings on one seed do not give independent samples.
