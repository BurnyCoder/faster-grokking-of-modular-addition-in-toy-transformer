# Matched screening comparisons

The comparison is the specific Muon setting highlighted in the original summary. The full [configuration table](configurations.md) includes unsuccessful runs and settings tested on fewer seeds. No claim about the best possible baseline follows.

For each matched seed subtract candidate time from Muon time in updates, capping both at the search deadline. Positive differences favor the candidate. A win is a strictly positive difference. The denominator excludes ties. The interval is the [exact 95% binomial interval](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html) for the probability of winning among non-ties under independent sampling and fixed settings. The two-sided sign test uses equal win and loss probabilities. These nominal calculations ignore selection on the same seeds and multiple comparisons. They illustrate the resolution of the sample and cannot establish superiority.

| Task | Candidate | Wins | Mean updates saved | Nominal interval | Nominal p |
|---|---|---:|---:|---:|---:|
| One layer · addition 30% | A · Go-MUON + clip | 1/3 | -353.3 | 0.008–0.906 | 1.000 |
| One layer · addition 30% | B · AngularMuown | 3/3 | +823.3 | 0.292–1.000 | 0.250 |
| Two layers · addition 50% | A · Go-MUON + clip | 3/3 | +353.3 | 0.292–1.000 | 0.250 |
| Two layers · addition 50% | B · AngularMuown | 3/3 | +420.0 | 0.292–1.000 | 0.250 |
| Two layers · addition 30% | A · Go-MUON + clip | 1/2 | +2,850.0 | 0.013–0.987 | 1.000 |
| Two layers · addition 30% | B · AngularMuown | 2/2 | +6,150.0 | 0.158–1.000 | 0.500 |
| Division | A · Go-MUON + clip | 2/3 | +83.3 | 0.094–0.992 | 1.000 |
| Division | B · AngularMuown | 3/3 | +376.7 | 0.292–1.000 | 0.250 |
| Permutation composition | A · Go-MUON + clip | 3/3 | +1,613.3 | 0.292–1.000 | 0.250 |
| Permutation composition | B · AngularMuown | 3/3 | +1,763.3 | 0.292–1.000 | 0.250 |

## Trace each comparison

- One layer · addition 30%, A · Go-MUON + clip — [101](../../results/stage3/S3-01_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s101.json) · [102](../../results/stage3/S3-03_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s102.json) · [103](../../results/stage3/S3-03_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s103.json)
- One layer · addition 30%, B · AngularMuown — [101](../../results/stage3/S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s101.json) · [102](../../results/stage3/S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s102.json) · [103](../../results/stage3/S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s103.json)
- One layer · addition 30%, Muon comparison — [101](../../results/stage3/S3-04_ctrl_muon_pe5_lr0.10_wd0.50_noclip_s101.json) · [102](../../results/stage3/S3-05_base_muon_pe5_lr0.10_wd0.50_noclip_s102.json) · [103](../../results/stage3/S3-05_base_muon_pe5_lr0.10_wd0.50_noclip_s103.json)
- Two layers · addition 50%, A · Go-MUON + clip — [101](../../results/stage4/S4-01A_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s101.json) · [102](../../results/stage4/S4-01B_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s102.json) · [103](../../results/stage4/S4-01B_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s103.json)
- Two layers · addition 50%, B · AngularMuown — [101](../../results/stage4/S4-01A_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s101.json) · [102](../../results/stage4/S4-01B_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s102.json) · [103](../../results/stage4/S4-01B_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s103.json)
- Two layers · addition 50%, Muon comparison — [101](../../results/stage4/S4-01A_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s101.json) · [102](../../results/stage4/S4-01B_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s102.json) · [103](../../results/stage4/S4-01B_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s103.json)
- Two layers · addition 30%, A · Go-MUON + clip — [101](../../results/stage4/S4-01B2_p97_30_bs512_candA_go_muon_pe5_clip1.75_s101.json) · [102](../../results/stage4/S4-01B2_p97_30_bs512_candA_go_muon_pe5_clip1.75_s102.json)
- Two layers · addition 30%, B · AngularMuown — [101](../../results/stage4/S4-01B2_p97_30_bs512_candB_angmuown_pe5_lr0.06_wd0.10_s101.json) · [102](../../results/stage4/S4-01B2_p97_30_bs512_candB_angmuown_pe5_lr0.06_wd0.10_s102.json)
- Two layers · addition 30%, Muon comparison — [101](../../results/stage4/S4-01B2_p97_30_bs512_base_muon_pe5_lr0.03_wd0.10_s101.json) · [102](../../results/stage4/S4-01B2_p97_30_bs512_base_muon_pe5_lr0.03_wd0.10_s102.json)
- Division, A · Go-MUON + clip — [101](../../results/stage4/S4-02_moddiv_candA_go_muon_pe5_clip1.75_s101.json) · [102](../../results/stage4/S4-02_moddiv_candA_go_muon_pe5_clip1.75_s102.json) · [103](../../results/stage4/S4-02_moddiv_candA_go_muon_pe5_clip1.75_s103.json)
- Division, B · AngularMuown — [101](../../results/stage4/S4-02_moddiv_candB_angmuown_pe5_lr0.06_wd0.10_s101.json) · [102](../../results/stage4/S4-02_moddiv_candB_angmuown_pe5_lr0.06_wd0.10_s102.json) · [103](../../results/stage4/S4-02_moddiv_candB_angmuown_pe5_lr0.06_wd0.10_s103.json)
- Division, Muon comparison — [101](../../results/stage4/S4-02_moddiv_base_muon_pe5_lr0.03_wd0.10_s101.json) · [102](../../results/stage4/S4-02_moddiv_base_muon_pe5_lr0.03_wd0.10_s102.json) · [103](../../results/stage4/S4-02_moddiv_base_muon_pe5_lr0.03_wd0.10_s103.json)
- Permutation composition, A · Go-MUON + clip — [101](../../results/stage4/S4-02_s5_candA_go_muon_pe5_clip1.75_s101.json) · [102](../../results/stage4/S4-02_s5_candA_go_muon_pe5_clip1.75_s102.json) · [103](../../results/stage4/S4-02_s5_candA_go_muon_pe5_clip1.75_s103.json)
- Permutation composition, B · AngularMuown — [101](../../results/stage4/S4-02_s5_candB_angmuown_pe5_lr0.06_wd0.10_s101.json) · [102](../../results/stage4/S4-02_s5_candB_angmuown_pe5_lr0.06_wd0.10_s102.json) · [103](../../results/stage4/S4-02_s5_candB_angmuown_pe5_lr0.06_wd0.10_s103.json)
- Permutation composition, Muon comparison — [101](../../results/stage4/S4-02_s5_base_muon_pe5_lr0.03_wd0.10_s101.json) · [102](../../results/stage4/S4-02_s5_base_muon_pe5_lr0.03_wd0.10_s102.json) · [103](../../results/stage4/S4-02_s5_base_muon_pe5_lr0.03_wd0.10_s103.json)
