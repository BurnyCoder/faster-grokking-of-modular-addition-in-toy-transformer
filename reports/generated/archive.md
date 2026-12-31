# Archive checks

The archive contains **269 screening runs** and 101,625 recorded evaluations. Of these runs, **171** met the sustained criterion, **98** did not and **56** fell below 95% after reaching 99% within budget. Numerical failures account for 1 of the non-finishers. A run can recover from a drop in accuracy and later qualify. All 171 early stops have a qualifying window. None of the archived runs used confirmation seeds. The archive supports screening comparisons. It cannot establish a state-of-the-art result.

The [reconstruction](../../docs/data/audit.json) contains 159 distinct settings under the specified grouping. 100 have a single run. Only 51 have exactly the full screening triplet. The [archive checks](../../scripts/audit_archive.py) reported 0 discrepancies in the fields they compare. See [observation coverage](monitoring.md) for nonfinite losses, inconsistent gradient summaries and limitations of the historical counters. Matched each saved configuration against its log. Checked 28,471 logged evaluations for accuracy and available training time at the printed precision, plus 1,614 logged example strings. The logs contain a subset of evaluations and examples and share the trainer that wrote the results. Agreement establishes internal consistency only. Across 9 Track 1A task, split and seed groups, 9 have identical initial held-out accuracy and loss within each group. This supports a common start but cannot establish equality of every weight.

## Replication and missing evidence

- [S2-02_go_muon_svd_noclip_lr0.08_wd0.25_stockce_s101](../../results/stage2/S2-02_go_muon_svd_noclip_lr0.08_wd0.25_stockce_s101.json) first reached 99% at 510. Sustained time was 510.
- [S3-00_diag_go_muon_svd_stockce_centered_s101](../../results/stage3/S3-00_diag_go_muon_svd_stockce_centered_s101.json) first reached 99% at 670. Sustained time was DNF.

These runs share a seed and settings. The first is a success and the repeat is a non-finisher. No causal explanation follows from the records. The following logs have no separate current result JSON. Keep them outside the primary denominator and retain them as provenance.

- [S1-01_candA_go_muon_pe5_rowclip_s101_20261230_170328.log](../../logs/S1-01_candA_go_muon_pe5_rowclip_s101_20261230_170328.log)
- [S3-02_track1b_cmuon_harmonic_n1_s101_20261231_004008.log](../../logs/S3-02_track1b_cmuon_harmonic_n1_s101_20261231_004008.log)
- [S3-02_track1b_cmuon_harmonic_n1_s101_20261231_040119.log](../../logs/S3-02_track1b_cmuon_harmonic_n1_s101_20261231_040119.log)
- [S3-02_track1b_cmuon_harmonic_n2_s101_20261231_004814.log](../../logs/S3-02_track1b_cmuon_harmonic_n2_s101_20261231_004814.log)

## Recorded resource use

Summed training counters equal 21.66 hours. They exclude evaluation and are neither elapsed project time nor an invoice. Maximum reported allocated GPU memory was 346.0 MiB. Maximum sampled process memory was 2.12 GiB. Median sampled CPU utilization was 29.7%. Snapshots cannot establish continuous GPU or CPU utilization. No cloud charge was incurred for this CPU audit.
