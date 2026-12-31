# Screening observations and stopping rules

Each row groups [original results](../../results/) by stage and batch policy. The [calculator](../../scripts/monitoring_table.py) reads each evaluation history and its own schedule. See the [independent review](../reviews/monitoring-fidelity.md).

| Stage and batch | Runs | Logged rows | Scheduled rows absent | Scheduled rows absent or invalid | Early stops | Stops verified | All drop flags | Valid flags | Valid flags at or above threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [stage1](../../results/stage1/) full | 1 | 361 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| [stage2](../../results/stage2/) full | 28 | 11,841 | 0 | 0 | 9 | 9 | 1,016 | 1,016 | 196 |
| [stage3](../../results/stage3/) full | 101 | 40,184 | 0 | 365 | 74 | 74 | 7,676 | 7,311 | 5,522 |
| [stage4](../../results/stage4/) minibatch | 123 | 42,474 | 0 | 0 | 79 | 79 | 0 | 0 | 0 |
| [stage4](../../results/stage4/) full | 16 | 6,765 | 0 | 0 | 9 | 9 | 1,772 | 1,772 | 600 |
| **Total** | 269 | 101,625 | 0 | 365 | 171 | 171 | 10,465 | 10,100 | 6,319 |

The schedule includes initialization, periodic evaluations and the last update. Drop flags may coincide with scheduled rows. Only the finite prefix of each history supplies valid measurements. The last column counts flags whose recorded training accuracy already met the trigger threshold. It cannot reveal an unmeasured earlier state.

An early stop is verified when the uninterrupted sequence of recorded test accuracies at or above the [registered threshold](../preregistration.md) starts within the search budget and ends exactly one configured horizon later at the final update. This checks observed windows only. It cannot certify uninterrupted accuracy between evaluations.

## Other checks on complete finite histories

Among 268 finite runs the 56 recorded probes each match the first observed test drop below 95% after a 99% crossing within the search budget. The final update lacks a diagnostic in 0 runs. The final gradient cosine differs from the aligned diagnostic in 1 of the finite runs. The number of raw, centered or common-mode power shares outside [0, 1] is 0.

In 9,598 minibatch evaluations, the archived update fraction differs from the number of examples seen divided by the training set size by more than 1e-10. In 79 runs, the estimated work to the qualifying start charges every update at the nominal batch size despite at least one shorter batch. The difference affects estimates of work per example. It does not change observed update counts or measured counters.
