# Stage 4 · Different tasks and initializations

The [independent two-layer results](../../generated/january.md) separate
verification from onset and show how the timing order depends on the seed.
Direct replication requires [matched architecture and monitoring](../../reviews/2027-01-01-independent.md#handoff-for-retraining).

[Raw records](../../../results/stage4/) · [Per-setting results](../../generated/configurations.md) · [Lessons](learnings.md) · [Technical review](../../reviews/technical-audit.md)

The standard historical “Power 2L” models use a **local two-layer pre-normalization architecture**. Their attention residual adds the unnormalized input. [Grokfast](https://github.com/ironjr/grokfast/blob/93b2248e351d4bb9e4dda8ac32a6999b8970404b/main.py#L16-L40) adds a normalized input, and the [original OpenAI model](https://github.com/openai/grok/blob/3d64b1d8c1d595dd8ebdb7771998823f1b14c7b3/grok/transformer.py#L201-L236) uses post-normalization. These experiments trained separate models from scratch for each task. They measure how well training recipes work after retuning, with no transfer of learned weights between tasks.

![Screening results for the local two-layer model and initialization controls](../../../assets/stage4_generalization_controls.png)

## Recorded progress

<!-- AUTO:STAGE4_PROGRESS:START -->
The addition comparison below uses the local pre-LayerNorm model. The same held-out pairs guided selection and evaluation. The shorter follow-up and absence of independent confirmation limit all comparisons.
<!-- AUTO:STAGE4_PROGRESS:END -->

## Addition modulo 97 · 50% training share, batch size 512

The first sweep and selected repeats used the local model without a prescribed initial row norm. Candidate A had a lower median sustained update count than B. Candidate B had the shorter median training counter. Timing and update count answer different questions.

<!-- AUTO:STAGE4_POWER50_TABLE:START -->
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
<!-- AUTO:STAGE4_POWER50_TABLE:END -->

## Addition modulo 97 · 30% training share, batch size 512

This subset is incomplete. AdamW has an additional seed relative to the other entries. Candidate A crossed early on the common seeds, yet candidate B sustained the threshold earlier. Compare paired outcomes on their shared seeds only.

<!-- AUTO:STAGE4_POWER30_TABLE:START -->
| Task · train share · track | Setting | Seeds | Sustained steps | Budget + window | Restricted mean | Median seconds¹ | DNF | Runs with collapse |
|---|---|---|---|---:|---:|---:|---:|---:|
| mod_add_power · 30% · 1A | Local two-layer model 30% BS=512: AdamW (lr=1e-3, wd=1.0) + log1p-CE | 101 / 102 / 103 | DNF / DNF / DNF | 10,000 + 5,000 | 10,000.0 | — | 3 | 3 |
| mod_add_power · 30% · 1A | Local two-layer model 30% BS=512: Lion + RowClip (c=1.75, lr=1e-3, wd=0.1, init=None) + log1p-CE | 101 / 102 | 9,100 / DNF | 10,000 + 5,000 | 9,550.0 | — | 1 | 0 |
| mod_add_power · 30% · 1A | Local two-layer model 30% BS=512: Muon (PE5, lr=0.03, wd=0.10, aux=1e-3) + log1p-CE | 101 / 102 | 4,950 / DNF | 10,000 + 5,000 | 7,475.0 | — | 1 | 0 |
| mod_add_power · 30% · 1A | Local two-layer model 30% BS=512: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE | 101 / 102 | 5,150 / 4,100 | 10,000 + 5,000 | 4,625.0 | 393.49 | 0 | 1 |
| mod_add_power · 30% · 1A | Local two-layer model 30% BS=512: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE | 101 / 102 | 1,520 / 1,130 | 10,000 + 5,000 | 1,325.0 | 56.87 | 0 | 0 |
| mod_add_power · 30% · 1A | Local two-layer model 30% BS=512: Candidate B alternative C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.03, wd=0.25) + log1p-CE | 101 / 102 | DNF / DNF | 10,000 + 5,000 | 10,000.0 | — | 2 | 1 |

¹ Seconds to the qualifying start are summarized only for groups in which every run qualified. DNF means no recorded sustained crossing within budget. Restricted means count such runs at the search deadline. Repeated settings on one seed do not give independent samples.
<!-- AUTO:STAGE4_POWER30_TABLE:END -->

## Modular division

With nonzero divisor $b$, the answer is $a b^{-1}\bmod 97$. Swapping arguments can change the label or give an invalid divisor. This is an order-sensitive operation. The permutation task below provides the non-abelian group test. See the [data builder](../../../src/fastgrok/data.py).

<!-- AUTO:STAGE4_MODDIV_TABLE:START -->
| Task · train share · track | Setting | Seeds | Sustained steps | Budget + window | Restricted mean | Median seconds¹ | DNF | Runs with collapse |
|---|---|---|---|---:|---:|---:|---:|---:|
| mod_div_power · 50% · control | Mod-Div p=97: AdamW (lr=1e-3, wd=1.0) + log1p-CE | 101 / 102 / 103 | 3,050 / DNF / DNF | 10,000 + 5,000 | 7,683.3 | — | 2 | 3 |
| mod_div_power · 50% · control | Mod-Div p=97: Lion + RowClip (c=1.75, lr=1e-3, wd=0.1, init=None) + log1p-CE | 101 / 102 / 103 | 6,000 / 3,600 / 6,500 | 10,000 + 5,000 | 5,366.7 | 125.26 | 0 | 0 |
| mod_div_power · 50% · control | Mod-Div p=97: Muon (PE5, lr=0.03, wd=0.10, aux=1e-3) + log1p-CE | 101 / 102 / 103 | 600 / 900 / 760 | 10,000 + 5,000 | 753.3 | 26.81 | 0 | 0 |
| mod_div_power · 50% · control | Mod-Div p=97: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE | 101 / 102 / 103 | 170 / 1,650 / 190 | 10,000 + 5,000 | 670.0 | 16.82 | 0 | 0 |
| mod_div_power · 50% · control | Mod-Div p=97: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE | 101 / 102 / 103 | 370 / 380 / 380 | 10,000 + 5,000 | 376.7 | 16.86 | 0 | 0 |
| mod_div_power · 50% · control | Mod-Div p=97: Candidate B alternative C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.03, wd=0.25) + log1p-CE | 101 / 102 / 103 | 500 / DNF / DNF | 10,000 + 5,000 | 6,833.3 | — | 2 | 1 |

¹ Seconds to the qualifying start are summarized only for groups in which every run qualified. DNF means no recorded sustained crossing within budget. Restricted means count such runs at the search deadline. Repeated settings on one seed do not give independent samples.
<!-- AUTO:STAGE4_MODDIV_TABLE:END -->

## Permutation composition

For permutations $a,b\in S_5$ the label indexes $b\circ a$, meaning apply $a$ first. Historical examples printed the opposite order. The integer targets follow the [reference dataset](https://github.com/NiftyliuS/cliptogrok/blob/ae365513f6c4795dc1c8adf2815314b48e5d6832/datasets.py#L38-L53). The separate spherical control replaces LayerNorm with a different normalization scheme and sometimes qualified, so a universal failure claim is unsupported.

<!-- AUTO:STAGE4_S5_TABLE:START -->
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
<!-- AUTO:STAGE4_S5_TABLE:END -->

## Separate initialization tracks

Track 2A projects selected weights to a sphere of radius 1.75 on the local two-layer model. The clipping set differs from [Clip to Grok](https://github.com/NiftyliuS/cliptogrok), despite an archival label containing “verbatim”. Track 2B combines normalized readout with scaling by 1/16 of token embeddings, positions **and the readout matrix** on the one-layer model. [Hampton et al.](https://arxiv.org/pdf/2611.03156#page=4) describe scaling the first two. Keep these interventions separate from ordinary initialization and from each other.

<!-- AUTO:STAGE4_TRACK2_TABLE:START -->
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
<!-- AUTO:STAGE4_TRACK2_TABLE:END -->

## Handoff for missing runs

The [stage registry](../../../scripts/run_stage.py) names the remaining historical batch `stage4b2_power_30_and_fullbatch`. Its original invocation was `uv run python scripts/run_stage.py --stage stage4b2_power_30_and_fullbatch`. This historical command skips existing results. The [current runner](../../../docs/reproduction.md) requires a separate `--output-root` for new runs using this grid. The outstanding 30% minibatch cells and the separate 50% full-batch sweep are listed in the [run plan](../../runs.md).

The [new monitoring policy](../../reviews/monitoring-fidelity.md) covers training drops omitted from the original minibatch schedule. Use fresh IDs and compare complete matched groups under one version. A separate upstream-reproduction experiment must also match architecture, initializations, clipping scope and training settings. Keep the saved local results intact. The random orthogonal update control is in the [configuration inventory](../../generated/configurations.md). Failure under this intervention only constrains that intervention.
