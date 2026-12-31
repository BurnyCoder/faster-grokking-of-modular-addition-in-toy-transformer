# Crossing, verification and final accuracy

Reconstruction from [all runs](configurations.md) using [integer counts](../../scripts/record_checks.py). The [machine-readable checks](record-checks.json) include every run and split. These are retrospective comparisons of selected settings. The training counters exclude separate evaluations and diagnostics.

Of 98 runs without a qualifying window, **59 ended at or above 99%**. In 3 cases the first recorded 99% came after the search deadline. An absent in-budget crossing does not imply the threshold was never reached.

- [S2-02_adamw_rowclip_c4.0_lr3e-3_wd1.0_s101](../../results/stage2/S2-02_adamw_rowclip_c4.0_lr3e-3_wd1.0_s101.json) first reached 99% at update 12,750 after a 10,000-update search.
- [S2-02_lion_rowclip_c4.0_lr1e-3_wd0.1_s101](../../results/stage2/S2-02_lion_rowclip_c4.0_lr1e-3_wd0.1_s101.json) first reached 99% at update 12,350 after a 10,000-update search.
- [S4-01B_base_adamw_lr3e-4_wd0.5_s101](../../results/stage4/S4-01B_base_adamw_lr3e-4_wd0.5_s101.json) first reached 99% at update 9,750 after a 6,000-update search.

## When could the result be known?

The registered metric uses the start of the qualifying interval. Verification requires observing its full duration. The second counter uses the first evaluation at or after the interval ends. Times are medians of the same seeds. A dash withholds both medians when any seed lacks a qualifying window. Follow the seed links for raw counters.

| Task | Setting | Seeds | Median seconds to start | Median seconds through verification |
|---|---|---|---:|---:|
| One layer · addition 30% | A · Go-MUON + clip | [101](../../results/stage3/S3-01_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s101.json) / [102](../../results/stage3/S3-03_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s102.json) / [103](../../results/stage3/S3-03_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s103.json) | 75.90 | 328.00 |
| One layer · addition 30% | B · AngularMuown | [101](../../results/stage3/S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s101.json) / [102](../../results/stage3/S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s102.json) / [103](../../results/stage3/S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s103.json) | 14.29 | 174.54 |
| One layer · addition 30% | Muon comparison | [101](../../results/stage3/S3-04_ctrl_muon_pe5_lr0.10_wd0.50_noclip_s101.json) / [102](../../results/stage3/S3-05_base_muon_pe5_lr0.10_wd0.50_noclip_s102.json) / [103](../../results/stage3/S3-05_base_muon_pe5_lr0.10_wd0.50_noclip_s103.json) | 31.99 | 163.23 |
| Two layers · addition 50% | A · Go-MUON + clip | [101](../../results/stage4/S4-01A_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s101.json) / [102](../../results/stage4/S4-01B_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s102.json) / [103](../../results/stage4/S4-01B_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s103.json) | 24.01 | 476.44 |
| Two layers · addition 50% | B · AngularMuown | [101](../../results/stage4/S4-01A_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s101.json) / [102](../../results/stage4/S4-01B_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s102.json) / [103](../../results/stage4/S4-01B_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s103.json) | 11.56 | 246.26 |
| Two layers · addition 50% | Muon comparison | [101](../../results/stage4/S4-01A_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s101.json) / [102](../../results/stage4/S4-01B_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s102.json) / [103](../../results/stage4/S4-01B_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s103.json) | 24.17 | 211.36 |
| Two layers · addition 30% | A · Go-MUON + clip | [101](../../results/stage4/S4-01B2_p97_30_bs512_candA_go_muon_pe5_clip1.75_s101.json) / [102](../../results/stage4/S4-01B2_p97_30_bs512_candA_go_muon_pe5_clip1.75_s102.json) | 393.49 | 809.54 |
| Two layers · addition 30% | B · AngularMuown | [101](../../results/stage4/S4-01B2_p97_30_bs512_candB_angmuown_pe5_lr0.06_wd0.10_s101.json) / [102](../../results/stage4/S4-01B2_p97_30_bs512_candB_angmuown_pe5_lr0.06_wd0.10_s102.json) | 56.87 | 278.66 |
| Two layers · addition 30% | Muon comparison | [101](../../results/stage4/S4-01B2_p97_30_bs512_base_muon_pe5_lr0.03_wd0.10_s101.json) / [102](../../results/stage4/S4-01B2_p97_30_bs512_base_muon_pe5_lr0.03_wd0.10_s102.json) | — | — |
| Division | A · Go-MUON + clip | [101](../../results/stage4/S4-02_moddiv_candA_go_muon_pe5_clip1.75_s101.json) / [102](../../results/stage4/S4-02_moddiv_candA_go_muon_pe5_clip1.75_s102.json) / [103](../../results/stage4/S4-02_moddiv_candA_go_muon_pe5_clip1.75_s103.json) | 16.82 | 439.70 |
| Division | B · AngularMuown | [101](../../results/stage4/S4-02_moddiv_candB_angmuown_pe5_lr0.06_wd0.10_s101.json) / [102](../../results/stage4/S4-02_moddiv_candB_angmuown_pe5_lr0.06_wd0.10_s102.json) / [103](../../results/stage4/S4-02_moddiv_candB_angmuown_pe5_lr0.06_wd0.10_s103.json) | 16.86 | 232.33 |
| Division | Muon comparison | [101](../../results/stage4/S4-02_moddiv_base_muon_pe5_lr0.03_wd0.10_s101.json) / [102](../../results/stage4/S4-02_moddiv_base_muon_pe5_lr0.03_wd0.10_s102.json) / [103](../../results/stage4/S4-02_moddiv_base_muon_pe5_lr0.03_wd0.10_s103.json) | 26.81 | 190.06 |
| Permutation composition | A · Go-MUON + clip | [101](../../results/stage4/S4-02_s5_candA_go_muon_pe5_clip1.75_s101.json) / [102](../../results/stage4/S4-02_s5_candA_go_muon_pe5_clip1.75_s102.json) / [103](../../results/stage4/S4-02_s5_candA_go_muon_pe5_clip1.75_s103.json) | 36.48 | 466.08 |
| Permutation composition | B · AngularMuown | [101](../../results/stage4/S4-02_s5_candB_angmuown_pe5_lr0.06_wd0.10_s101.json) / [102](../../results/stage4/S4-02_s5_candB_angmuown_pe5_lr0.06_wd0.10_s102.json) / [103](../../results/stage4/S4-02_s5_candB_angmuown_pe5_lr0.06_wd0.10_s103.json) | 25.84 | 249.79 |
| Permutation composition | Muon comparison | [101](../../results/stage4/S4-02_s5_base_muon_pe5_lr0.03_wd0.10_s101.json) / [102](../../results/stage4/S4-02_s5_base_muon_pe5_lr0.03_wd0.10_s102.json) / [103](../../results/stage4/S4-02_s5_base_muon_pe5_lr0.03_wd0.10_s103.json) | 80.06 | 256.06 |

## Coverage

Both accuracy fractions were consistent with integer counts at 101,260 finite evaluations. Excluded 365 observations with nonfinite losses from the count checks. All 3,228 stored example operands, targets and correctness flags matched the reconstructed held-out order and task rules across 16 splits. Of these, 3,216 had usable ranked scores. This checks internal consistency. It cannot verify unsaved predictions. The archived CPU counts for 43 endpoints agree with final fractions. See [stored CPU measurements](../../results/audit/endpoints.json) and [monitoring](monitoring.md).
