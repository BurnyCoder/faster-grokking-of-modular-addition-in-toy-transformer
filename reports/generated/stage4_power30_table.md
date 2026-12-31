| Task · train share · track | Setting | Seeds | Sustained steps | Budget + window | Restricted mean | Median seconds¹ | DNF | Runs with collapse |
|---|---|---|---|---:|---:|---:|---:|---:|
| mod_add_power · 30% · 1A | Local two-layer model 30% BS=512: AdamW (lr=1e-3, wd=1.0) + log1p-CE | 101 / 102 / 103 | DNF / DNF / DNF | 10,000 + 5,000 | 10,000.0 | — | 3 | 3 |
| mod_add_power · 30% · 1A | Local two-layer model 30% BS=512: Lion + RowClip (c=1.75, lr=1e-3, wd=0.1, init=None) + log1p-CE | 101 / 102 | 9,100 / DNF | 10,000 + 5,000 | 9,550.0 | — | 1 | 0 |
| mod_add_power · 30% · 1A | Local two-layer model 30% BS=512: Muon (PE5, lr=0.03, wd=0.10, aux=1e-3) + log1p-CE | 101 / 102 | 4,950 / DNF | 10,000 + 5,000 | 7,475.0 | — | 1 | 0 |
| mod_add_power · 30% · 1A | Local two-layer model 30% BS=512: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE | 101 / 102 | 5,150 / 4,100 | 10,000 + 5,000 | 4,625.0 | 393.49 | 0 | 1 |
| mod_add_power · 30% · 1A | Local two-layer model 30% BS=512: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE | 101 / 102 | 1,520 / 1,130 | 10,000 + 5,000 | 1,325.0 | 56.87 | 0 | 0 |
| mod_add_power · 30% · 1A | Local two-layer model 30% BS=512: Candidate B alternative C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.03, wd=0.25) + log1p-CE | 101 / 102 | DNF / DNF | 10,000 + 5,000 | 10,000.0 | — | 2 | 1 |

¹ Seconds to the qualifying start are summarized only for groups in which every run qualified. DNF means no recorded sustained crossing within budget. Restricted means count such runs at the search deadline. Repeated settings on one seed do not give independent samples.
