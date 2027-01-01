# Stage 3 · Choosing candidates on screening data

See the [grid chronology and control matching](../../reviews/2027-01-01-optimizers.md)
and [Harmonic and operand-swap checks](../../generated/january.md#independent-predictions-and-swaps).
The selected one-layer A learning rate was used before the amendment listing it.

[Run records](../../../results/stage3/) · [All configurations](../../generated/configurations.md) · [Lessons](learnings.md) · [Protocol](../../preregistration.md)

Which training recipes merit a fresh test? S3-00 revisited numerical diagnostics. S3-01 explored alternatives for candidate B. S3-02 changed the objective or readout. S3-03 through S3-05 expanded baseline and candidate settings and repeated selected comparisons. The [stage registry](../../../scripts/run_stage.py) and saved configurations specify which factors varied. Screening included the seed used to choose settings in earlier stages.

![Three-seed screening and diagnostics](../../../assets/stage3_selection_gate.png)

## Descriptive results

<!-- AUTO:STAGE3_SUMMARY:START -->
The table below shows selected screening groups. The ranking is exploratory. Some groups pool settings across stages. For all configurations, including those without a full seed triplet, see the configuration table.
<!-- AUTO:STAGE3_SUMMARY:END -->

## Selected configurations on seeds 101, 102 and 103

Some groups include earlier runs of the same configuration. A complete triplet provides a paired description on those seeds. The [archive](../../generated/archive.md) shows that many settings lack such a triplet. Ranking these groups after selection cannot establish the fastest published method.

<!-- AUTO:STAGE3_3SEED_TABLE:START -->
| Rank ↓ | Origin | Method (prior `log1p`-CE unless noted) · our Nanda-style 1L `p=113` 30%, `10k+5k` | Steps by seed ↓ | Median steps ↓ | Mean steps ↓ | Median seconds ↓ | Seeds with collapse ↓ | Median `N_eff` / `cfam` (diagnostics) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Our recipe** · Hübler et al.’s optimizer + prior methods | Selected B: AngularMuown (PE5, lr=0.10, wd=0.50, no-clip) | `460 / 450 / 400` | **450** | 436.7 | **14.29 s** | `0/3` | `2.6` / `98.9%` |
| 2 | **Our recipe** · Hübler et al.’s optimizer + prior methods | CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.35, no-clip) | `470 / 630 / 480` | **480** | 526.7 | **14.83 s** | `0/3` | `1.9` / `99.0%` |
| 3 | **Our variant** · Liang et al.’s optimizer + prior methods | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50, no-clip) | `600 / 1,050 / 580` | **600** | 743.3 | **18.07 s** | `0/3` | `6.7` / `88.3%` |
| 4 | **Our recipe** · Hübler et al.’s optimizer + prior methods | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.50, no-clip) | `650 / 990 / 480` | **650** | 706.7 | **19.46 s** | `0/3` | `3.0` / `99.2%` |
| 5 | **Our recipe** · Hübler et al.’s optimizer + prior methods | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, no-clip) | `1,200 / 810 / 800` | **810** | 936.7 | **24.07 s** | `0/3` | `1.9` / `99.0%` |
| 6 | **Our variant** · Liang et al.’s optimizer + prior methods | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, no-clip) | `810 / 790 / 1,480` | **810** | 1,026.7 | **24.49 s** | `0/3` | `7.8` / `96.0%` |
| 7 | **Our variant** · Liang et al.’s optimizer + prior methods | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25) + RowClip c=4 | `880 / 920 / 990` | **920** | 930.0 | **26.38 s** | `0/3` | `6.2` / `96.0%` |
| 8 | **Our variant** · Liang et al.’s optimizer + prior methods | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50) + RowClip c=4 | `1,030 / 650 / 1,180` | **1,030** | 953.3 | **30.58 s** | `0/3` | `7.2` / `83.8%` |
| 9 | **Prior baseline** · Jordan et al. | Selected baseline: Muon (PE5, lr=0.10, wd=0.50, no-clip) | `1,190 / 1,680 / 910` | **1,190** | 1,260.0 | **31.99 s** | `0/3` | `55.9` / `40.2%` |
| 10 | **Prior baseline** · Vyas et al. | Baseline: SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) | `1,200 / 1,070 / 1,230` | **1,200** | 1,166.7 | **65.88 s** | `0/3` | `5.0` / `84.9%` |
| 11 | **Prior baseline** · Jordan et al. | Baseline: Muon (PE5, lr=0.06, wd=0.50, no-clip) | `1,440 / 1,890 / 1,200` | **1,440** | 1,510.0 | **38.17 s** | `0/3` | `55.8` / `39.6%` |
| 12 | **Our recipe** · Che’s optimizer + prior methods | Selected A: Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip c=4 | `1,200 / 1,440 / 2,200` | **1,440** | 1,613.3 | **75.90 s** | `0/3` | `55.1` / `52.0%` |
| 13 | **Prior baseline** · Jordan et al. | Baseline: Muon (PE5, lr=0.06, wd=0.25, no-clip) | `1,440 / 2,100 / 1,370` | **1,440** | 1,636.7 | **35.55 s** | `0/3` | `55.9` / `58.2%` |
| 14 | **Our recipe** · Che’s optimizer + prior methods | CandA Alt: Go-MUON (PE5, K=4, lr=0.04, wd=0.20, no-clip) | `1,030 / 1,520 / 1,590` | **1,520** | 1,380.0 | **76.84 s** | `0/3` | `54.8` / `55.0%` |
| 15 | **Our control** · prior optimizer by Jordan et al. | Precision control: Muon (PE5, lr=0.04, wd=0.2) + CE on float64-cast logits | `2,050 / 2,600 / 2,200` | **2,200** | 2,283.3 | **58.69 s** | `0/3` | `47.0` / `—` |
| 16 | **Our control** · prior optimizer by Jordan et al. | Precision control: Muon (PE5, lr=0.04, wd=0.2) + log1p-CE | `2,200 / 3,050 / 2,150` | **2,200** | 2,466.7 | **62.22 s** | `0/3` | `48.3` / `—` |
| 17 | **Prior baseline** · Loshchilov and Hutter | Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0) | `3,900 / 2,800 / 2,350` | **2,800** | 3,016.7 | **36.03 s** | `0/3` | `2.1` / `99.9%` |
| 18 | **Prior baseline** · Loshchilov and Hutter | Baseline: AdamW (lr=3e-3, wd=2.0) | `9,650 / 2,850 / DNF` | **9,650** | unresolved | **unresolved** | `2/3` | `2.2` / `99.7%` |
| 19 | **Prior baseline** · Loshchilov and Hutter | Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0) | `2,450 / DNF / DNF` | **DNF** | unresolved | **unresolved** | `2/3` | `1.4` / `—` |
| 20 | **Prior baseline** · Loshchilov and Hutter | Baseline: AdamW (lr=3e-3, wd=3.0) | `3,100 / DNF / DNF` | **DNF** | unresolved | **unresolved** | `2/3` | `1.6` / `—` |

Fewer steps (`T_s99`) and seconds (`W_s99`) to sustained 99% accuracy are better. Steps are shown for seeds 101 / 102 / 103. We rank by median steps, then seeds with a collapse, mean steps and median seconds. DNF means no qualifying interval within budget. Non-finishers rank at budget + 1. The mean step and median time require all three observations.

**No preferred direction.** `N_eff` is the effective number of Fourier modes based on uncentered power. `cfam` measures the class-centered share of power in the addition family. A dash means at least one seed lacks that measurement.
<!-- AUTO:STAGE3_3SEED_TABLE:END -->

## Stage 3 records

The [log inventory](../../generated/archive.md#replication-and-missing-evidence) also identifies earlier Harmonic attempts without separate result files. Exclude these from the count of distinct archived records and retain them as provenance.

<!-- AUTO:STAGE3_TABLE:START -->
| Run ID | Stage | Track | Task | Method | Seed | T_tr99 | T_s95 | T_f99 | T_s99 | W_s95 / W_s99 | Collapse episodes | Min Post-99 | Final Test | ms/step |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S3-00_base_egd_rsvd36_lr3e-3_wd3.0_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | EGD-RSVD (r=36) + AdamW (lr=3e-3, wd=3.0) + log1p-CE | `101` | 100 | 3,250 | 3,300 | 3,300 | 202.09s / 205.03s | 0 | 99.41% | 100.00% | 60.95 |
| `S3-00_base_grokfast_ema_a095_l5_lr3e-3_wd3_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | Grokfast-EMA (a=0.95, l=5.0) + AdamW (lr=3e-3, wd=3.0) + log1p-CE | `101` | DNF | DNF | DNF | DNF | DNF / DNF | 0 | — | 56.83% | 12.06 |
| `S3-00_base_lion_rowclip_c4_lr1e-3_wd1.0_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | Lion + RowClip (c=4.0, lr=1e-3, wd=1.0, init=None) + log1p-CE | `101` | 240 | 3,250 | 9,450 | DNF | 42.92s / DNF | 0 | 96.35% | 98.42% | 13.79 |
| `S3-00_base_lion_rowclip_c4_lr1e-3_wd3.0_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | Lion + RowClip (c=4.0, lr=1e-3, wd=3.0, init=None) + log1p-CE | `101` | 290 | 3,000 | 4,000 | DNF | 43.18s / DNF | 0 | 95.39% | 98.17% | 14.94 |
| `S3-00_base_lion_rowclip_c4_lr3e-3_wd1.0_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | Lion + RowClip (c=4.0, lr=3e-3, wd=1.0, init=None) + log1p-CE | `101` | 550 | DNF | DNF | DNF | DNF / DNF | 0 | — | 96.00% | 13.64 |
| `S3-00_base_lion_rowclip_c4_lr3e-3_wd3.0_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | Lion + RowClip (c=4.0, lr=3e-3, wd=3.0, init=None) + log1p-CE | `101` | 340 | DNF | 1,510 | DNF | DNF / DNF | 56 | 73.82% | 99.37% | 15.78 |
| `S3-00_base_orthograd_sgd_lr0.1_mom0.9_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | OrthoGrad + SGD (lr=0.1, mom=0.9, wd=0) + log1p-CE (numerical failure at update 960) | `101` | 930 | DNF | DNF | DNF | DNF / DNF | 0 | — | — | 14.27 |
| `S3-00_base_orthograd_stablemax_lr3e-3_wd0_s101` | `stage3` | `1B` | mod_add_nanda (p=113, 30%) | OrthoGrad + StableMax + AdamW (lr=3e-3, wd=0) | `101` | 3,100 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.46% | 13.83 |
| `S3-00_base_soap_lr3e-3_wd1.0_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | SOAP (lr=3e-3, wd=1.0, aux_wd=1.0) + log1p-CE | `101` | 60 | 2,900 | 3,000 | 3,000 | 165.51s / 170.93s | 0 | 99.15% | 100.00% | 58.01 |
| `S3-00_base_soap_lr3e-3_wd3.0_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) + log1p-CE | `101` | 70 | 1,140 | 1,200 | 1,200 | 62.79s / 65.88s | 0 | 99.14% | 99.98% | 56.30 |
| `S3-00_base_stablemax_adamw_lr3e-3_wd3.0_s101` | `stage3` | `1B` | mod_add_nanda (p=113, 30%) | StableMax + AdamW (lr=3e-3, wd=3.0) | `101` | 3,100 | DNF | 6,250 | DNF | DNF / DNF | 22 | 86.96% | 100.00% | 11.92 |
| `S3-00_diag_go_muon_svd_stockce_centered_s101` | `stage3` | `control` | mod_add_nanda (p=113, 30%) | Control: Go-MUON (Exact SVD, no-clip) + stock fp32 CE (centered DFT) | `101` | 40 | 440 | 670 | DNF | 39.56s / DNF | 0 | 98.51% | 99.70% | 83.67 |
| `S3-01_candA_go_muon_pe5_lr0.03_wd0.25_clip4_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.03, wd=0.25) + RowClip (c=4.0) + log1p-CE | `101` | 80 | 1,620 | 1,820 | 1,820 | 79.60s / 89.57s | 0 | 99.00% | 99.70% | 49.81 |
| `S3-01_candA_go_muon_pe5_lr0.03_wd0.25_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.03, wd=0.25, no-clip) + log1p-CE | `101` | 80 | 1,230 | 1,340 | 1,340 | 57.96s / 63.07s | 0 | 99.11% | 99.68% | 49.28 |
| `S3-01_candA_go_muon_pe5_lr0.04_wd0.20_clip4_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.04, wd=0.20) + RowClip (c=4.0) + log1p-CE | `101` | 60 | 1,200 | 1,300 | 1,300 | 62.14s / 67.14s | 0 | 99.16% | 99.47% | 50.66 |
| `S3-01_candA_go_muon_pe5_lr0.04_wd0.20_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.04, wd=0.20, no-clip) + log1p-CE | `101` | 60 | 930 | 1,030 | 1,030 | 47.11s / 52.15s | 0 | 99.08% | 99.88% | 50.45 |
| `S3-01_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.04, wd=0.25) + RowClip (c=4.0) + log1p-CE | `101` | 60 | 1,060 | 1,200 | 1,200 | 56.27s / 63.12s | 0 | 99.07% | 99.57% | 52.20 |
| `S3-01_candA_go_muon_pe5_lr0.04_wd0.25_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.04, wd=0.25, no-clip) + log1p-CE | `101` | 60 | 1,290 | 1,590 | 2,400 | 65.20s / 121.16s | 0 | 98.85% | 99.62% | 50.46 |
| `S3-01_candA_go_muon_pe5_lr0.04_wd0.50_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.04, wd=0.50, no-clip) + log1p-CE | `101` | 80 | 3,450 | DNF | DNF | 173.11s / DNF | 0 | — | 95.48% | 50.18 |
| `S3-01_candA_go_muon_pe5_lr0.06_wd0.25_clip4_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE | `101` | 50 | 640 | 1,550 | 1,550 | 32.71s / 80.05s | 0 | 99.04% | 99.51% | 51.31 |
| `S3-01_candA_go_muon_pe5_lr0.06_wd0.25_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE | `101` | 50 | 570 | 620 | 1,900 | 28.97s / 96.08s | 0 | 96.44% | 99.73% | 50.56 |
| `S3-01_candA_go_muon_pe5_lr0.06_wd0.50_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE | `101` | 60 | DNF | DNF | DNF | DNF / DNF | 0 | — | 95.08% | 49.81 |
| `S3-01_candB_angmuown_pe5_lr0.04_wd0.2_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.04, wd=0.2, c_ang=1e-3) + log1p-CE | `101` | 130 | 1,200 | 1,240 | 1,240 | 40.23s / 41.34s | 0 | 99.04% | 100.00% | 30.54 |
| `S3-01_candB_angmuown_pe5_lr0.06_wd0.25_clip4_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE | `101` | 140 | 1,410 | 1,450 | 1,450 | 45.41s / 46.73s | 0 | 99.16% | 100.00% | 32.59 |
| `S3-01_candB_angmuown_pe5_lr0.06_wd0.25_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, c_ang=2e-3) + log1p-CE | `101` | 150 | 1,170 | 1,200 | 1,200 | 36.47s / 37.43s | 0 | 99.27% | 100.00% | 31.20 |
| `S3-01_candB_cmuon_pe5_lr0.04_wd0.2_clip4_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.04, wd=0.2) + RowClip (c=4.0) + log1p-CE | `101` | 80 | 740 | 920 | 920 | 22.54s / 27.95s | 0 | 99.15% | 100.00% | 29.80 |
| `S3-01_candB_cmuon_pe5_lr0.04_wd0.2_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.04, wd=0.2, no-clip) + log1p-CE | `101` | 60 | 810 | 1,000 | 1,000 | 20.55s / 25.39s | 0 | 99.31% | 100.00% | 25.84 |
| `S3-01_candB_cmuon_pe5_lr0.06_wd0.25_clip4_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE | `101` | 130 | 460 | 580 | 880 | 12.34s / 23.49s | 0 | 98.83% | 99.71% | 26.76 |
| `S3-01_candB_cmuon_pe5_lr0.06_wd0.25_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE | `101` | 110 | 500 | 640 | 810 | 15.38s / 24.49s | 0 | 98.17% | 100.00% | 28.59 |
| `S3-01_candB_cmuon_pe5_lr0.06_wd0.50_clip4_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50) + RowClip (c=4.0) + log1p-CE | `101` | 110 | 500 | 630 | 1,030 | 14.54s / 30.58s | 0 | 98.94% | 99.97% | 30.84 |
| `S3-01_candB_cmuon_pe5_lr0.06_wd0.50_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE | `101` | 100 | 520 | 600 | 600 | 15.77s / 18.07s | 0 | 99.02% | 99.84% | 28.96 |
| `S3-01_candB_hyperball_pe5_lr0.04_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: MuonHyperball (PE5, lr=0.04, init-radius) + log1p-CE | `101` | 330 | DNF | DNF | DNF | DNF / DNF | 0 | — | 18.60% | 31.49 |
| `S3-01_candB_hyperball_pe5_lr0.06_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: MuonHyperball (PE5, lr=0.06, init-radius) + log1p-CE | `101` | 340 | DNF | DNF | DNF | DNF / DNF | 0 | — | 17.31% | 28.04 |
| `S3-01_candB_muon_pe5_lr0.04_wd0.2_clip4_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: Muon (PE5, lr=0.04, wd=0.2) + RowClip (c=4.0) + log1p-CE | `101` | 50 | 2,750 | 3,000 | 3,000 | 71.09s / 77.82s | 0 | 99.11% | 99.94% | 25.61 |
| `S3-01_candB_muon_pe5_lr0.06_wd0.25_clip4_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: Muon (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE | `101` | 40 | 1,620 | 1,730 | 1,730 | 41.97s / 44.81s | 0 | 99.07% | 100.00% | 27.19 |
| `S3-01_candB_muon_pe5_lr0.06_wd0.25_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: Muon (PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE | `101` | 40 | 1,300 | 1,440 | 1,440 | 31.49s / 35.55s | 0 | 99.07% | 100.00% | 25.51 |
| `S3-01_candB_muon_pe5_lr0.06_wd0.25_ogiface_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: Muon (PE5, lr=0.06, wd=0.25) + OrthoGrad-Interface + log1p-CE | `101` | 40 | 880 | 9,900 | DNF | 24.42s / DNF | 1 | 87.11% | 98.99% | 27.07 |
| `S3-01_candB_muon_pe5_lr0.06_wd0.50_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: Muon (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE | `101` | 50 | 1,300 | 1,440 | 1,440 | 34.65s / 38.17s | 0 | 99.04% | 99.72% | 26.40 |
| `S3-01_candB_normuon_pe5_lr0.04_wd0.2_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AdaptiveMuon (NorMuon run ID, PE5, lr=0.04, wd=0.2, no-clip) + log1p-CE | `101` | 90 | DNF | 7,100 | DNF | DNF / DNF | 6 | 81.72% | 97.93% | 28.48 |
| `S3-01_candB_normuon_pe5_lr0.06_wd0.25_clip4_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AdaptiveMuon (NorMuon run ID, PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE | `101` | 80 | DNF | 9,450 | DNF | DNF / DNF | 5 | 84.06% | 97.32% | 28.87 |
| `S3-01_candB_normuon_pe5_lr0.06_wd0.25_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AdaptiveMuon (NorMuon run ID, PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE | `101` | 90 | DNF | 9,700 | DNF | DNF / DNF | 5 | 84.42% | 97.54% | 28.07 |
| `S3-02_track1b_cmuon_harmonic_n1_s101` | `stage3` | `1B` | mod_add_nanda (p=113, 30%) | Track 1B: C-Muon (mask rescaled, decay unscaled) (PE5) + RowClip + Harmonic (n=1, Euclidean eval) | `101` | DNF | DNF | DNF | DNF | DNF / DNF | 0 | — | 25.13% | 30.83 |
| `S3-02_track1b_cmuon_harmonic_n2_s101` | `stage3` | `1B` | mod_add_nanda (p=113, 30%) | Track 1B: C-Muon (mask rescaled, decay unscaled) (PE5) + RowClip + Harmonic (n=2, Euclidean eval) | `101` | 320 | 1,621 | 430 | DNF | 52.07s / DNF | 5 | 92.01% | 97.99% | 33.21 |
| `S3-02_track1b_cmuon_r2g_s101` | `stage3` | `1B` | mod_add_nanda (p=113, 30%) | Track 1B: C-Muon (mask rescaled, decay unscaled) (PE5) + RowClip + R2G (a=0.08) | `101` | 110 | 460 | 740 | 1,610 | 13.57s / 46.92s | 0 | 98.72% | 99.81% | 30.87 |
| `S3-02_track1b_cmuon_stablemax_s101` | `stage3` | `1B` | mod_add_nanda (p=113, 30%) | Track 1B: C-Muon (mask rescaled, decay unscaled) (PE5) + RowClip + StableMax | `101` | 70 | 1,040 | 1,110 | 1,130 | 32.53s / 34.91s | 0 | 98.64% | 99.97% | 28.87 |
| `S3-02_track1b_gomuon_r2g_s101` | `stage3` | `1B` | mod_add_nanda (p=113, 30%) | Track 1B: Go-MUON (PE5, lr=0.04) + RowClip + R2G (a=0.08) | `101` | 60 | 600 | 670 | DNF | 30.87s / DNF | 0 | 95.75% | 95.88% | 51.90 |
| `S3-03_adamw_lr3e-3_wd3.0_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=3e-3, wd=3.0) + log1p-CE | `102` | 170 | DNF | 2,050 | DNF | DNF / DNF | 31 | 65.89% | 100.00% | 13.61 |
| `S3-03_adamw_lr3e-3_wd3.0_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=3e-3, wd=3.0) + log1p-CE | `103` | 190 | DNF | 1,840 | DNF | DNF / DNF | 15 | 53.74% | 100.00% | 13.31 |
| `S3-03_adamw_rowclip_c4.0_lr3e-3_wd3.0_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0, init=None) + log1p-CE | `102` | 170 | DNF | 2,500 | DNF | DNF / DNF | 23 | 63.40% | 100.00% | 13.62 |
| `S3-03_adamw_rowclip_c4.0_lr3e-3_wd3.0_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0, init=None) + log1p-CE | `103` | 190 | DNF | 1,960 | DNF | DNF / DNF | 11 | 55.31% | 100.00% | 13.87 |
| `S3-03_base_soap_lr3e-3_wd3.0_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) + log1p-CE | `102` | 80 | 1,020 | 1,070 | 1,070 | 57.16s / 59.82s | 0 | 99.12% | 100.00% | 57.95 |
| `S3-03_base_soap_lr3e-3_wd3.0_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) + log1p-CE | `103` | 70 | 1,160 | 1,230 | 1,230 | 65.34s / 69.11s | 0 | 99.03% | 100.00% | 56.69 |
| `S3-03_candA_go_muon_pe5_lr0.04_wd0.20_noclip_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.04, wd=0.20, no-clip) + log1p-CE | `102` | 60 | 1,230 | 1,520 | 1,520 | 61.90s / 76.84s | 0 | 99.07% | 99.64% | 50.65 |
| `S3-03_candA_go_muon_pe5_lr0.04_wd0.20_noclip_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.04, wd=0.20, no-clip) + log1p-CE | `103` | 60 | 1,350 | 1,590 | 1,590 | 67.47s / 79.12s | 0 | 99.05% | 99.81% | 49.94 |
| `S3-03_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.04, wd=0.25) + RowClip (c=4.0) + log1p-CE | `102` | 60 | 1,110 | 1,440 | 1,440 | 58.72s / 75.90s | 0 | 99.02% | 99.80% | 50.93 |
| `S3-03_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandA: Go-MUON (PE5, lr=0.04, wd=0.25) + RowClip (c=4.0) + log1p-CE | `103` | 60 | 1,170 | 1,470 | 2,200 | 58.83s / 112.46s | 0 | 98.97% | 99.35% | 51.19 |
| `S3-03_candB_angmuown_pe5_lr0.06_wd0.25_noclip_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, c_ang=2e-3) + log1p-CE | `102` | 140 | 790 | 810 | 810 | 23.46s / 24.00s | 0 | 99.68% | 100.00% | 30.19 |
| `S3-03_candB_angmuown_pe5_lr0.06_wd0.25_noclip_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, c_ang=2e-3) + log1p-CE | `103` | 210 | 770 | 800 | 800 | 23.20s / 24.07s | 0 | 99.16% | 100.00% | 33.48 |
| `S3-03_candB_cmuon_pe5_lr0.06_wd0.25_clip4_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE | `102` | 120 | 540 | 740 | 920 | 15.55s / 26.38s | 0 | 98.64% | 100.00% | 29.42 |
| `S3-03_candB_cmuon_pe5_lr0.06_wd0.25_clip4_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE | `103` | 160 | 490 | 760 | 990 | 14.46s / 28.61s | 0 | 98.58% | 100.00% | 29.54 |
| `S3-03_candB_cmuon_pe5_lr0.06_wd0.25_noclip_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE | `102` | 130 | 520 | 720 | 790 | 15.36s / 23.05s | 0 | 98.86% | 100.00% | 29.85 |
| `S3-03_candB_cmuon_pe5_lr0.06_wd0.25_noclip_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE | `103` | 120 | 430 | 590 | 1,480 | 11.70s / 41.92s | 0 | 98.32% | 100.00% | 28.67 |
| `S3-03_candB_cmuon_pe5_lr0.06_wd0.50_noclip_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE | `102` | 120 | 550 | 620 | 1,050 | 14.92s / 28.23s | 0 | 98.91% | 99.97% | 27.33 |
| `S3-03_candB_cmuon_pe5_lr0.06_wd0.50_noclip_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE | `103` | 100 | 500 | 580 | 580 | 13.44s / 15.54s | 0 | 99.16% | 100.00% | 27.67 |
| `S3-03_candB_muon_pe5_lr0.06_wd0.25_noclip_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: Muon (PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE | `102` | 40 | 1,920 | 2,100 | 2,100 | 53.29s / 58.07s | 0 | 99.15% | 100.00% | 28.19 |
| `S3-03_candB_muon_pe5_lr0.06_wd0.25_noclip_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: Muon (PE5, lr=0.06, wd=0.25, no-clip) + log1p-CE | `103` | 50 | 1,230 | 1,370 | 1,370 | 31.36s / 35.17s | 0 | 99.03% | 100.00% | 26.58 |
| `S3-03_muon_pe5_lr0.04_wd0.2_fp64ce_s102` | `stage3` | `control` | mod_add_nanda (p=113, 30%) | Control: Muon (PE5, lr=0.04, wd=0.2) + CE on float64-cast logits | `102` | 50 | 2,400 | 2,600 | 2,600 | 69.08s / 74.36s | 0 | 99.14% | 100.00% | 28.12 |
| `S3-03_muon_pe5_lr0.04_wd0.2_fp64ce_s103` | `stage3` | `control` | mod_add_nanda (p=113, 30%) | Control: Muon (PE5, lr=0.04, wd=0.2) + CE on float64-cast logits | `103` | 50 | 2,100 | 2,200 | 2,200 | 55.50s / 58.69s | 0 | 99.07% | 100.00% | 27.14 |
| `S3-03_muon_pe5_lr0.04_wd0.2_log1p_s102` | `stage3` | `control` | mod_add_nanda (p=113, 30%) | Control: Muon (PE5, lr=0.04, wd=0.2) + log1p-CE (fp64 parity) | `102` | 50 | 2,850 | 3,050 | 3,050 | 76.98s / 81.96s | 0 | 99.19% | 100.00% | 27.67 |
| `S3-03_muon_pe5_lr0.04_wd0.2_log1p_s103` | `stage3` | `control` | mod_add_nanda (p=113, 30%) | Control: Muon (PE5, lr=0.04, wd=0.2) + log1p-CE (fp64 parity) | `103` | 50 | 2,050 | 2,150 | 2,150 | 59.68s / 62.22s | 0 | 99.09% | 100.00% | 27.80 |
| `S3-04_base_adamw_lr2e-3_wd3.0_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=2e-3, wd=3.0) + log1p-CE | `101` | 220 | 8,050 | 8,050 | 8,050 | 92.99s / 92.99s | 0 | 99.06% | 99.99% | 12.49 |
| `S3-04_base_adamw_lr2e-3_wd3.0_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=2e-3, wd=3.0) + log1p-CE | `102` | 190 | 4,400 | 4,450 | 4,450 | 51.51s / 52.12s | 0 | 99.97% | 100.00% | 12.71 |
| `S3-04_base_adamw_lr3e-3_wd2.0_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=3e-3, wd=2.0) + log1p-CE | `101` | 140 | 9,639 | 3,700 | 9,650 | 126.76s / 126.91s | 4 | 63.11% | 100.00% | 13.39 |
| `S3-04_base_adamw_lr3e-3_wd2.0_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=3e-3, wd=2.0) + log1p-CE | `102` | 130 | 2,800 | 2,850 | 2,850 | 32.28s / 32.84s | 0 | 99.97% | 100.00% | 13.22 |
| `S3-04_base_adamw_lr3e-3_wd2.0_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=3e-3, wd=2.0) + log1p-CE | `103` | 170 | DNF | 3,000 | DNF | DNF / DNF | 8 | 60.19% | 100.00% | 13.54 |
| `S3-04_base_adamw_rowclip_c4_lr3e-3_wd2.0_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0, init=None) + log1p-CE | `101` | 140 | 3,850 | 3,900 | 3,900 | 46.53s / 47.12s | 0 | 99.60% | 100.00% | 13.48 |
| `S3-04_base_adamw_rowclip_c4_lr3e-3_wd2.0_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0, init=None) + log1p-CE | `102` | 130 | 2,750 | 2,800 | 2,800 | 35.40s / 36.03s | 0 | 99.78% | 100.00% | 14.30 |
| `S3-04_base_adamw_rowclip_c4_lr3e-3_wd2.0_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0, init=None) + log1p-CE | `103` | 170 | 2,350 | 2,350 | 2,350 | 28.22s / 28.22s | 0 | 99.73% | 100.00% | 13.36 |
| `S3-04_base_muon_pe5_lr0.06_wd0.50_noclip_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | Muon (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE | `102` | 50 | 1,720 | 1,890 | 1,890 | 45.91s / 51.28s | 0 | 99.09% | 99.73% | 27.31 |
| `S3-04_base_muon_pe5_lr0.06_wd0.50_noclip_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | Muon (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE | `103` | 50 | 1,000 | 1,200 | 1,200 | 27.40s / 32.81s | 0 | 99.08% | 99.75% | 26.87 |
| `S3-04_base_soap_lr3e-3_wd5.0_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | SOAP (lr=3e-3, wd=5.0, aux_wd=5.0) + log1p-CE | `101` | 90 | 800 | 1,340 | 1,340 | 47.92s / 78.88s | 0 | 99.02% | 99.79% | 58.42 |
| `S3-04_base_soap_lr6e-3_wd3.0_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | SOAP (lr=6e-3, wd=3.0, aux_wd=3.0) + log1p-CE | `101` | 50 | 1,000 | 450 | 1,080 | 63.85s / 68.74s | 1 | 33.87% | 100.00% | 59.46 |
| `S3-04_candB_angmuown_pe5_lr0.06_wd0.50_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.50, c_ang=2e-3) + log1p-CE | `101` | 180 | 630 | 650 | 650 | 18.92s / 19.46s | 0 | 99.47% | 100.00% | 31.50 |
| `S3-04_candB_angmuown_pe5_lr0.06_wd0.50_noclip_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.50, c_ang=2e-3) + log1p-CE | `102` | 160 | 970 | 990 | 990 | 31.12s / 31.82s | 0 | 99.80% | 100.00% | 32.22 |
| `S3-04_candB_angmuown_pe5_lr0.06_wd0.50_noclip_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.50, c_ang=2e-3) + log1p-CE | `103` | 230 | 460 | 480 | 480 | 15.51s / 16.25s | 0 | 99.25% | 100.00% | 31.64 |
| `S3-04_candB_angmuown_pe5_lr0.10_wd0.35_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.35, c_ang=2e-3) + log1p-CE | `101` | 200 | 450 | 470 | 470 | 14.14s / 14.83s | 0 | 99.24% | 100.00% | 32.55 |
| `S3-04_candB_cmuon_pe5_lr0.06_wd0.50_clip4_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50) + RowClip (c=4.0) + log1p-CE | `102` | 120 | 520 | 610 | 650 | 15.23s / 18.87s | 0 | 98.72% | 100.00% | 30.02 |
| `S3-04_candB_cmuon_pe5_lr0.06_wd0.50_clip4_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50) + RowClip (c=4.0) + log1p-CE | `103` | 130 | 490 | 630 | 1,180 | 15.64s / 34.73s | 0 | 98.90% | 99.96% | 29.71 |
| `S3-04_ctrl_muon_pe5_lr0.08_wd0.25_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | Muon (PE5, lr=0.08, wd=0.25, no-clip) + log1p-CE | `101` | 40 | 1,240 | 1,360 | 1,360 | 35.61s / 38.62s | 0 | 99.07% | 100.00% | 27.26 |
| `S3-04_ctrl_muon_pe5_lr0.10_wd0.35_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | Muon (PE5, lr=0.1, wd=0.35, no-clip) + log1p-CE | `101` | 70 | 1,080 | 1,240 | 1,240 | 31.74s / 36.09s | 0 | 99.11% | 99.96% | 28.95 |
| `S3-04_ctrl_muon_pe5_lr0.10_wd0.50_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | Muon (PE5, lr=0.1, wd=0.5, no-clip) + log1p-CE | `101` | 40 | 970 | 1,190 | 1,190 | 26.40s / 31.99s | 0 | 99.09% | 99.77% | 26.37 |
| `S3-04_ctrl_muon_pe5_lr0.12_wd0.50_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | Muon (PE5, lr=0.12, wd=0.5, no-clip) + log1p-CE | `101` | 60 | DNF | 1,020 | DNF | DNF / DNF | 6 | 84.46% | 99.56% | 27.17 |
| `S3-04_diag_go_muon_svd_log1p_centered_s101` | `stage3` | `control` | mod_add_nanda (p=113, 30%) | Control: Go-MUON (Exact SVD, no-clip) + log1p-CE (centered DFT) | `101` | 40 | 480 | 560 | DNF | 41.85s / DNF | 0 | 98.11% | 99.11% | 85.60 |
| `S3-05_base_muon_pe5_lr0.10_wd0.50_noclip_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | Muon (PE5, lr=0.10, wd=0.50, no-clip) + log1p-CE | `102` | 40 | 1,480 | 1,680 | 1,680 | 39.05s / 44.06s | 0 | 99.02% | 99.99% | 25.95 |
| `S3-05_base_muon_pe5_lr0.10_wd0.50_noclip_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | Muon (PE5, lr=0.10, wd=0.50, no-clip) + log1p-CE | `103` | 60 | 810 | 910 | 910 | 20.71s / 23.29s | 0 | 99.03% | 99.73% | 25.79 |
| `S3-05_candB_angmuown_pe5_lr0.10_wd0.35_noclip_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.35, c_ang=2e-3) + log1p-CE | `102` | 220 | 620 | 630 | 630 | 37.84s / 38.18s | 0 | 99.63% | 100.00% | 34.93 |
| `S3-05_candB_angmuown_pe5_lr0.10_wd0.35_noclip_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.35, c_ang=2e-3) + log1p-CE | `103` | 210 | 460 | 480 | 480 | 13.78s / 14.43s | 0 | 99.47% | 100.00% | 30.36 |
| `S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.50, c_ang=2e-3) + log1p-CE | `101` | 250 | 450 | 460 | 460 | 14.45s / 14.79s | 0 | 99.11% | 100.00% | 31.97 |
| `S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s102` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.50, c_ang=2e-3) + log1p-CE | `102` | 230 | 440 | 450 | 450 | 14.04s / 14.29s | 0 | 99.72% | 100.00% | 31.34 |
| `S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s103` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.50, c_ang=2e-3) + log1p-CE | `103` | 220 | 390 | 400 | 400 | 13.79s / 14.15s | 0 | 99.21% | 100.00% | 33.12 |
| `S3-05_candB_cmuon_pe5_lr0.08_wd0.50_noclip_s101` | `stage3` | `1A` | mod_add_nanda (p=113, 30%) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.08, wd=0.50, no-clip) + log1p-CE | `101` | 150 | 430 | 500 | 650 | 11.65s / 17.95s | 0 | 96.29% | 100.00% | 27.24 |
<!-- AUTO:STAGE3_TABLE:END -->

## Interpreting the proposed follow-up settings

* **Candidate B.** AngularMuown with five Polar Express iterations, learning rate 0.10, weight decay 0.50, momentum 0.95, angular coefficient 0.002, exponent 1 and warmup 200. Its auxiliary AdamW uses rate 0.004 and decay 1. This unclipped local implementation had a lower median sustained step than the selected Muon reference. Keep C-Muon at 0.06 and 0.50 without clipping as a comparator. Its historical “unscaled” label obscures the mask rescaling described in the [technical review](../../reviews/technical-audit.md).
* **Candidate A.** The GO-MUON variant uses five Polar Express iterations, preconditioner refresh every four steps, rate 0.04, decay 0.25, momentum 0.8, row cap 4 and auxiliary AdamW at 0.004 with decay 0.8. The no-clip comparison also changes decay to 0.20. It cannot isolate clipping.
* **References.** Retain Muon at 0.10 and 0.50, SOAP at 0.003 and 3, and clipped AdamW at 0.003 and 2 as competitive settings. Their respective budgets and seed outcomes are in the [configuration table](../../generated/configurations.md). Compare methods under common budgets before drawing conclusions.

The same-seed GO-MUON SVD stock-loss run succeeded in Stage 2 and failed to sustain the target here. The [two records](../../generated/archive.md#replication-and-missing-evidence) establish non-replication. Numerical nondeterminism is a possibility, with no isolated cause. The [new CPU check of both Harmonic controls](../../reviews/method-fidelity.md) found identical terminal decisions under the original CPU calculation and direct distances. Only a new training comparison could establish the effect of this numerical change on the trajectory.

## Selected checkpoints

- [`fastgrok-s3-candB-angmuown-pe5-lr010-wd05-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-angmuown-pe5-lr010-wd05-nanda1l-p113)
- [`fastgrok-s3-candB-cmuon-pe5-wd05-noclip-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-cmuon-pe5-wd05-noclip-nanda1l-p113)
- [`fastgrok-s3-candB-cmuon-pe5-rowclip-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-cmuon-pe5-rowclip-nanda1l-p113)
- [`fastgrok-s3-candB-angmuown-pe5-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-angmuown-pe5-nanda1l-p113)
- [`fastgrok-s3-candA-go-muon-lr004-rowclip-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s3-candA-go-muon-lr004-rowclip-nanda1l-p113)
- [`fastgrok-s3-base-soap-wd3-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s3-base-soap-wd3-nanda1l-p113)
