# Independent checks on the screening archive

[Protocol](../january-protocol.md) · [Review](../reviews/2027-01-01-independent.md) · [Histories and log names](../../results/2027-01-01/histories.json) · [Selected checkpoints](../../results/2027-01-01/selection.json) · [CPU scores](../../results/2027-01-01/scores.json)

Reconstruction of 269 histories (101,625 evaluations) reproduced the recorded starts at both thresholds. All 28,471 printed accuracy pairs matched at log precision. Each history includes the scheduled checks through its last update.

The log is a subset of the JSON. In the complete histories, 18 below-threshold test scores round to 99.00%. All decisions use the stored accuracy before rounding. 1 run had nonfinite losses and remains a failure. 171 runs stopped before their planned total. 171 ended at verification. No later stability can be inferred.

## Sensitivity to individual seeds

Each entry subtracts the selected Muon median from the recipe median. Negative favors the recipe. Each omission removes that seed from both methods and averages the two remaining observations within each method. The configurations stay fixed. These are sensitivity checks, not confidence intervals. Seconds exclude separate evaluation and diagnostic work.

| Addition | Recipe | Quantity | All | Omit 101 | Omit 102 | Omit 103 |
|---|---|---|---:|---:|---:|---:|
| One layer | A | Updates | +250 | +525 | +650 | -115 |
| One layer | A | Start (s) | +43.91 | +60.51 | +60.15 | +31.49 |
| One layer | A | Verified (s) | +164.77 | +185.39 | +188.26 | +157.51 |
| One layer | B | Updates | -740 | -870 | -620 | -980 |
| One layer | B | Start (s) | -17.70 | -19.45 | -13.17 | -23.48 |
| One layer | B | Verified (s) | +11.31 | +11.92 | +18.86 | +4.37 |
| Two layers | A | Updates | -490 | -305 | -470 | -285 |
| Two layers | A | Start (s) | -0.17 | +9.63 | -3.64 | +15.69 |
| Two layers | A | Verified (s) | +265.07 | +258.39 | +257.82 | +275.05 |
| Two layers | B | Updates | -390 | -460 | -355 | -445 |
| Two layers | B | Start (s) | -12.61 | -15.52 | -10.40 | -15.44 |
| Two layers | B | Verified (s) | +34.89 | +22.29 | +40.55 | +27.95 |

**One layer · A** [S3-01_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s101](../../results/stage3/S3-01_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s101.json) · [S3-03_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s102](../../results/stage3/S3-03_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s102.json) · [S3-03_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s103](../../results/stage3/S3-03_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s103.json)

**One layer · B** [S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s101](../../results/stage3/S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s101.json) · [S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s102](../../results/stage3/S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s102.json) · [S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s103](../../results/stage3/S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s103.json)

**One layer · Muon** [S3-04_ctrl_muon_pe5_lr0.10_wd0.50_noclip_s101](../../results/stage3/S3-04_ctrl_muon_pe5_lr0.10_wd0.50_noclip_s101.json) · [S3-05_base_muon_pe5_lr0.10_wd0.50_noclip_s102](../../results/stage3/S3-05_base_muon_pe5_lr0.10_wd0.50_noclip_s102.json) · [S3-05_base_muon_pe5_lr0.10_wd0.50_noclip_s103](../../results/stage3/S3-05_base_muon_pe5_lr0.10_wd0.50_noclip_s103.json)

**Two layers · A** [S4-01A_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s101](../../results/stage4/S4-01A_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s101.json) · [S4-01B_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s102](../../results/stage4/S4-01B_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s102.json) · [S4-01B_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s103](../../results/stage4/S4-01B_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s103.json)

**Two layers · B** [S4-01A_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s101](../../results/stage4/S4-01A_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s101.json) · [S4-01B_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s102](../../results/stage4/S4-01B_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s102.json) · [S4-01B_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s103](../../results/stage4/S4-01B_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s103.json)

**Two layers · Muon** [S4-01A_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s101](../../results/stage4/S4-01A_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s101.json) · [S4-01B_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s102](../../results/stage4/S4-01B_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s102.json) · [S4-01B_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s103](../../results/stage4/S4-01B_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s103.json)

## Effect of observation frequency

Removing checks outside the regular schedule while keeping the final observation changed 7 qualifying starts. This would give 6 non-finishers an apparent success and change the start among existing successes in 1 case. This post hoc check holds stopping times fixed.

Keep checks at multiples of 10 through update 2,000 and multiples of 50 thereafter, plus the terminal row. This post hoc diagnostic removes observed information. It cannot estimate how many additional failures continuous testing would have detected.

| Affected run | All recorded checks | Regular plus final |
|---|---:|---:|
| [S3-03_adamw_lr3e-3_wd3.0_s103](../../results/stage3/S3-03_adamw_lr3e-3_wd3.0_s103.json) | DNF | 7050 |
| [S3-03_adamw_rowclip_c4.0_lr3e-3_wd3.0_s102](../../results/stage3/S3-03_adamw_rowclip_c4.0_lr3e-3_wd3.0_s102.json) | DNF | 3750 |
| [S3-03_adamw_rowclip_c4.0_lr3e-3_wd3.0_s103](../../results/stage3/S3-03_adamw_rowclip_c4.0_lr3e-3_wd3.0_s103.json) | DNF | 1960 |
| [S3-04_base_adamw_lr3e-3_wd2.0_s101](../../results/stage3/S3-04_base_adamw_lr3e-3_wd2.0_s101.json) | 9650 | 7600 |
| [S3-04_base_adamw_lr3e-3_wd2.0_s103](../../results/stage3/S3-04_base_adamw_lr3e-3_wd2.0_s103.json) | DNF | 4850 |
| [S4-03_track2B_hampton_angmuown_pe5_lr0.10_wd0.50_s102](../../results/stage4/S4-03_track2B_hampton_angmuown_pe5_lr0.10_wd0.50_s102.json) | DNF | 2050 |
| [S4-03_track2B_hampton_angmuown_pe5_lr0.10_wd0.50_s103](../../results/stage4/S4-03_track2B_hampton_angmuown_pe5_lr0.10_wd0.50_s103.json) | DNF | 1800 |

## Independent predictions and swaps

All 15 selected checkpoints reproduced the final training and held-out correct counts and all 180 saved example decisions and labels. The 13 addition models reproduced the diagonal power share within 1.8e-08 absolute error.

For the Harmonic model with exponent one, 93.3% of score variation followed the modular sum, yet only 25.1% of held-out answers were correct. Swapping the operands changed its answer for 0 of 3,094 pairs with both orders unseen. It got both orders right for only 759 pairs.

Each addition pair here has distinct operands. Count the unordered pair once, only when both orders were held out. The last column reports changes in the predicted class after swapping. Agreement can include two identical wrong answers. The power statistic uses the original numeric answer classes. Accuracy uses every output class. The Muon control with decay 0.35 is separate from the selected one-layer setting with decay 0.50.

| Run | Correct / held out | Diagonal share | Both correct / pairs | Changed |
|---|---:|---:|---:|---:|
| [S1-01_candA_go_muon_pe5_rowclip_s101](../../results/stage1/S1-01_candA_go_muon_pe5_rowclip_s101.json) | 8,892/8,939 | 52.79% | 3,077/3,094 | 7 |
| [S3-01_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s101](../../results/stage3/S3-01_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s101.json) | 8,901/8,939 | 52.04% | 3,080/3,094 | 6 |
| [S3-01_candA_go_muon_pe5_lr0.04_wd0.25_noclip_s101](../../results/stage3/S3-01_candA_go_muon_pe5_lr0.04_wd0.25_noclip_s101.json) | 8,905/8,939 | 52.31% | 3,080/3,094 | 3 |
| [S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s101](../../results/stage3/S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s101.json) | 8,939/8,939 | 98.86% | 3,094/3,094 | 0 |
| [S3-00_base_soap_lr3e-3_wd3.0_s101](../../results/stage3/S3-00_base_soap_lr3e-3_wd3.0_s101.json) | 8,937/8,939 | 85.29% | 3,093/3,094 | 0 |
| [S3-04_ctrl_muon_pe5_lr0.10_wd0.35_noclip_s101](../../results/stage3/S3-04_ctrl_muon_pe5_lr0.10_wd0.35_noclip_s101.json) | 8,935/8,939 | 49.11% | 3,094/3,094 | 0 |
| [S3-02_track1b_cmuon_harmonic_n1_s101](../../results/stage3/S3-02_track1b_cmuon_harmonic_n1_s101.json) | 2,246/8,939 | 93.30% | 759/3,094 | 0 |
| [S3-02_track1b_cmuon_harmonic_n2_s101](../../results/stage3/S3-02_track1b_cmuon_harmonic_n2_s101.json) | 8,759/8,939 | 91.61% | 3,036/3,094 | 0 |
| [S4-01B_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s102](../../results/stage4/S4-01B_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s102.json) | 4,702/4,705 | 77.52% | 1,181/1,183 | 2 |
| [S4-01B_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s102](../../results/stage4/S4-01B_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s102.json) | 4,705/4,705 | 93.21% | 1,183/1,183 | 0 |
| [S4-01B_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s102](../../results/stage4/S4-01B_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s102.json) | 4,705/4,705 | 99.58% | 1,183/1,183 | 0 |
| [S4-01B2_p97_30_bs512_candA_go_muon_pe5_clip1.75_s101](../../results/stage4/S4-01B2_p97_30_bs512_candA_go_muon_pe5_clip1.75_s101.json) | 6,587/6,587 | 94.84% | 2,293/2,293 | 0 |
| [S4-01B2_p97_30_bs512_candB_angmuown_pe5_lr0.06_wd0.10_s101](../../results/stage4/S4-01B2_p97_30_bs512_candB_angmuown_pe5_lr0.06_wd0.10_s101.json) | 6,587/6,587 | 98.66% | 2,293/2,293 | 0 |
| [S4-02_s5_candB_angmuown_pe5_lr0.06_wd0.10_s101](../../results/stage4/S4-02_s5_candB_angmuown_pe5_lr0.06_wd0.10_s101.json) | 7,200/7,200 | — | — | — |
| [S4-02_moddiv_candA_go_muon_pe5_clip1.75_s101](../../results/stage4/S4-02_moddiv_candA_go_muon_pe5_clip1.75_s101.json) | 4,656/4,656 | — | — | — |
