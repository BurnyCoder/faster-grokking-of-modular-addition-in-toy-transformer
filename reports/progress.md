# Progress and remaining experiments

## 1 January 2027 · Independent review

The [January protocol](january-protocol.md) covered the original histories, selective CPU inference and publication corrections. See the [checks by run](generated/january.md), [review and remaining experiments](reviews/2027-01-01-independent.md) and [public reproduction limits](../docs/reproduction.md#reproduce-the-january-2027-audit). Omitting a seed can reverse the one-layer step comparison for A. B retained its advantage over Muon in updates, while Muon retained the lower training counter at verification. These are development results. No confirmation pair, new study training run or GPU timing was added. The audit used local CPU resources. No paid compute job or waiting period remains.

## Archived endpoint measurements on 2026-12-31

Reconstructed 269 screening runs from 101,625 observations. 171 reached the sustained threshold and 98 did not, including 1 numerical failure. 56 runs dipped below 95% after reaching 99%. See [archive and historical resource measurements](generated/archive.md).

| Recorded stage | Result files |
|---|---:|
| [stage1](experiments/stage1/experiment.md) | 1 |
| [stage2](experiments/stage2/experiment.md) | 28 |
| [stage3](experiments/stage3/experiment.md) | 101 |
| [stage4](experiments/stage4/experiment.md) | 139 |

The saved CPU evaluation covered 43 retained final models from 269 recorded runs. 20 have [pinned public weights](generated/hub.json). The remaining 23 were available locally. There were 0 models with mismatched train or held-out correct counts and 0 mismatched example decisions.

The [local endpoint check](../results/audit/endpoints.json) used PyTorch 2.11.0+cpu and 4 threads. Its elapsed counter recorded 16.27 seconds. The process reported 63.67 CPU seconds since start and 312.0 MiB resident memory at the end. These measurements exclude the separate public downloads and Fourier check. No GPU or paid compute was used for the audit. Historical costs and continuous utilization were not recorded.

## Independent verification of the screening records

The [new count checks](generated/verification.md) separate first crossings, retained intervals and the time needed to verify them. See [observation coverage](generated/monitoring.md), the [selective CPU recheck](reviews/method-fidelity.md) and [retraining requirements](reviews/record-verification.md#handoff-for-retraining).

## Evidence and next decision

The [endpoint table](generated/endpoints.md), [paired contrasts](generated/paired.md), [manuscript](paper.pdf), [explorer](../docs/index.html) and [independent review](reviews/record-verification.md) describe screening. On one layer AngularMuown led Muon at onset but had a higher median counter through verification. On half-table two-layer addition the ranking depends on whether speed means steps or seconds.

No research training is active for this audit. No confirmation runs appear in the archive. The [matrix](runs.md) lists outstanding comparisons and the [handoff](reviews/record-verification.md#handoff-for-retraining) explains where new training is necessary. A completion date, remaining device hours and cost depend on the final reference designs and timing measurements. No waiting period is scheduled.

[Earlier status and projections](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer/blob/6e787db2fc44dc035f4628dce78a4bab738daaf8/reports/progress.md) are preserved for historical context.
