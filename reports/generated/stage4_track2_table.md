| Task · train share · track | Setting | Seeds | Sustained steps | Budget + window | Restricted mean | Median seconds¹ | DNF | Runs with collapse |
|---|---|---|---|---:|---:|---:|---:|---:|
| mod_add_power · 50% · 2 | Track 2A (Sphere 1.75, Clip to Grok adaptation): Lion + RowClip (c=1.75, wd=0, clip1d=True) + log1p-CE | 101 / 102 / 103 | DNF / 470 / DNF | 6,000 + 5,000 | 4,156.7 | — | 2 | 0 |
| mod_add_power · 50% · 2 | Track 2A (Sphere 1.75): AdamW (lr=1e-3, wd=1.0) + log1p-CE | 101 / 102 / 103 | DNF / DNF / DNF | 6,000 + 5,000 | 6,000.0 | — | 3 | 3 |
| mod_add_power · 50% · 2 | Track 2A (Sphere 1.75): CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE | 101 / 102 / 103 | 190 / 190 / 190 | 6,000 + 5,000 | 190.0 | 17.93 | 0 | 0 |
| mod_add_power · 50% · 2 | Track 2A (Sphere 1.75): CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE | 101 / 102 / 103 | 1,360 / 1,010 / 1,030 | 6,000 + 5,000 | 1,133.3 | 43.66 | 0 | 0 |
| mod_add_power · 50% · 2 | Track 2A (Sphere 1.75): Lion + RowClip (c=1.75, wd=0.1) + log1p-CE | 101 / 102 / 103 | 1,980 / DNF / DNF | 6,000 + 5,000 | 4,660.0 | — | 2 | 0 |
| mod_add_power · 50% · 2 | Track 2A (Sphere 1.75): Muon (PE5, lr=0.03, wd=0.10, aux=1e-3) + log1p-CE | 101 / 102 / 103 | 4,750 / 3,550 / 1,070 | 6,000 + 5,000 | 3,123.3 | 118.42 | 0 | 0 |
| mod_add_nanda · 30% · 2 | Track 2B (1/16+NormReadout): AdamW (lr=1e-3, wd=0.0) + log1p-CE | 101 / 102 / 103 | 210 / 190 / 180 | 6,000 + 5,000 | 193.3 | 2.43 | 0 | 0 |
| mod_add_nanda · 30% · 2 | Track 2B (1/16+NormReadout): AdamW (lr=3e-3, wd=1.0) + log1p-CE | 101 / 102 / 103 | DNF / DNF / DNF | 6,000 + 5,000 | 6,000.0 | — | 3 | 3 |
| mod_add_nanda · 30% · 2 | Track 2B (1/16+NormReadout): CandB AngularMuown (PE5, lr=0.10, wd=0.50) + log1p-CE | 101 / 102 / 103 | DNF / DNF / DNF | 6,000 + 5,000 | 6,000.0 | — | 3 | 3 |
| mod_add_nanda · 30% · 2 | Track 2B (1/16+NormReadout): Candidate B alternative C-Muon (PE5, lr=0.06, wd=0.50) + log1p-CE | 101 / 102 / 103 | 90 / 80 / 90 | 6,000 + 5,000 | 86.7 | 2.82 | 0 | 0 |
| mod_add_nanda · 30% · 2 | Track 2B (1/16+NormReadout): Muon (PE5, lr=0.10, wd=0.50) + log1p-CE | 101 / 102 / 103 | 60 / 60 / 60 | 6,000 + 5,000 | 60.0 | 1.69 | 0 | 0 |

¹ Seconds to the qualifying start are summarized only for groups in which every run qualified. DNF means no recorded sustained crossing within budget. Restricted means count such runs at the search deadline. Repeated settings on one seed do not give independent samples.
