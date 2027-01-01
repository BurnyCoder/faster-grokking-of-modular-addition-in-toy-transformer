# Run matrix and replication handoff

The [January checks](generated/january.md) re-evaluate a fixed subset of saved
weights and reconstruct the histories of all retained training runs. Count
these checks separately from the training matrix. For the next campaign see
the [conditions for retraining](reviews/2027-01-01-independent.md#handoff-for-retraining).

The [archive checks](generated/archive.md) give the recorded run and evaluation counts, missing attempts, seed coverage and resource measurements. The [full setting matrix](generated/configurations.md) links each seed to its JSON, including failures. See the [experiment index](experiments/experiments.md) for visualizations and selected checkpoints, the [Hub mapping](generated/hub.json) for revisions and the [audit data](../docs/data/audit.json) for reconstructed endpoints. The [original planning snapshot](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer/blob/6e787db2fc44dc035f4628dce78a4bab738daaf8/reports/runs.md) retains historical runtime and memory estimates. Those estimates are superseded by recorded counters where available.

## Recorded screening

Budgets below are planned search updates plus required follow-up. Some runs stopped once a complete qualifying window was observed. A first crossing is distinct from a sustained start. Unobserved dips cannot be reconstructed. Training counters exclude separate evaluation and diagnostic work. See the [metric definitions](experiments/experiments.md#reading-the-results) and [monitoring review](reviews/monitoring-fidelity.md), [verification times](generated/verification.md) and [decision by hypothesis](reviews/record-verification.md#registered-questions).

**One-layer addition** uses a bias-free ReLU transformer without layer normalization, modulus 113, a 30% ordered-pair training split and full-batch updates. **Two-layer addition** uses the local pre-normalization GELU transformer and modulus 97. Track 1A uses ordinary cross-entropy, usually the stable `log1p` formulation. Track 1B changes the objective or representation penalty. Track 2 changes initialization or readout. The [stage registry](../scripts/run_stage.py) specifies the planned cells. Archived JSON records determine the actual settings.

| Run IDs | Task and seeds | Configurations and comparisons | Search + window | Evidence |
|---|---|---|---|---|
| S1-01 | One layer, 101 | GO-MUON variant, Polar Express 5, refresh 4, rate 0.08, decay 0.25, cap 4. Earlier attempt under same ID used different settings. | 5,000 + 5,000 | [Exploratory pilot](experiments/stage1/experiment.md) |
| S2-01 | Random targets, 101 | Candidate A, independent uniform labels with replacement | 1,500 + 500 | [Control](../results/stage2/S2-01_ctrl_random_label_candA_s101.json) |
| S2-02 | One layer, 101 | AdamW, Lion, clipping, OrthoGrad, Grokfast-EMA, GradNorm, Muon, Lean5, SOAP, EGD and GO-MUON. Selected stock and higher-precision loss controls. | 10,000 + 5,000 or 5,000 + 5,000 for GO-MUON | [Baselines](experiments/stage2/experiment.md) |
| S2-03 | One layer, 101 | StableMax with AdamW, rate 0.003, zero weight decay | 10,000 + 5,000 | [Alternative loss](experiments/stage2/experiment.md) |
| S3-00, 01, 03–05 | One layer, selected subsets of 101–103 | Numerical repeat, Muon, NorMuon, Hyperball, C-Muon, AngularMuown, GO-MUON, additional baselines, clipping, learning-rate and decay sweeps | Usually 10,000 + 5,000. The SVD repeat uses 5,000 + 5,000. | [Selection](experiments/stage3/experiment.md) |
| S3-02 | One layer, 101 | C-Muon with StableMax, Harmonic exponents 1 and 2 or R2G. GO-MUON with R2G. | 10,000 + 5,000 | [Loss comparisons](experiments/stage3/learnings.md) |
| S4-01A, B1 | Two layers, 50%, batch 512, subsets of 101–103 | Initial sweep, boundary checks and selective repeats of candidates and references | 6,000 + 5,000 | [Half-table results](experiments/stage4/experiment.md) |
| S4-01B2 | Two layers, 30%, batch 512 | Candidate A, candidate B, C-Muon, Muon, Lion with clipping and AdamW | 10,000 + 5,000 | [Partial subset](experiments/stage4/experiment.md) |
| S4-02 | Local two-layer model, 50%, 101–103 | Division modulo 97, batch 512. Permutations $b\circ a$, batch 960, including a rigid spherical control. | 10,000 + 5,000 for division and 15,000 + 5,000 for permutations | [Separate task results](experiments/stage4/experiment.md) |
| S4-03 | One or two layers, subsets of 101–103 | Two-layer sphere projection at 1.75. One-layer token, position and readout scaling by 1/16 with normalized readout. Separate random orthogonal update control. | 6,000 + 5,000 | [Initialization controls](experiments/stage4/learnings.md) |

## Missing screening cells

For `stage4b2_power_30_and_fullbatch`, compare the [registry](../scripts/run_stage.py) with the [observed settings](generated/configurations.md). At 30% and batch size 512 the seed 103 AdamW result exists. That seed is missing for both candidates, C-Muon, Muon and clipped Lion. At 50% the independent full-batch arm for the same six settings on seeds 101–103 is absent. Its planned budget was 6,000 + 5,000. An absent trial is not a DNF.

The corrected monitoring policy changes when transient failures can be detected. Give any new experiment a fresh ID. Rerun complete paired groups under the same policy for inference. Preserve the local two-layer architecture for a local replication. A separate Grokfast-style block comparison can use `model.power_architecture="grokfast"`. For the two-table scaling replication use `model.scale_readout_with_embeddings=false` alongside the intended embedding scale and readout. Match the clipping set and initialization across compared arms. These options alone do not reproduce an external paper. See the [technical handoff](reviews/technical-audit.md).

## Future experiments

The frozen Campaign v2 schedule, resource budget, and strict `results/v2/` namespace are defined in [preregistration-v2.md](preregistration-v2.md) and [runs-v2.md](runs-v2.md).

Use the [retraining handoff](reviews/record-verification.md#handoff-for-retraining) before running any cells. The [current training loop](../src/fastgrok/trainer.py) measures full training accuracy after each update and continues past the first verified interval. Its follow-up and timing differ from the screening runs. Use a separate output root and version the full comparison.

The following rows retain the proposed schedule from the [study protocol](preregistration.md) and [historical matrix](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer/blob/6e787db2fc44dc035f4628dce78a4bab738daaf8/reports/runs.md). No row is an archived result. Freeze exact configurations, run order, eligibility criteria and hardware before executing.

| ID | Planned data and methods | Proposed seeds | Search + window | Purpose |
|---|---|---|---|---|
| S5-01 | Both addition models, full batches and batches of 512. Compare GO-MUON, exact SVD versus Polar Express, stock versus stable CE, clipping and auxiliary OrthoGrad. Vary AngularMuown components and include rescaled, unrescaled and norm-matched C-Muon. | 101–105 | 10,000 + 10,000 | Paired component ablations for H6 |
| S5-02 | One layer, 30% full batch. Polar Express iterations 1, 2, 3 and 5. Separate eager, device-resident, compiled and CUDA graph modes. | 101–105 | 10,000 + 10,000 | Accuracy and timing tradeoffs, H3b |
| S6-01 | One layer, 30% full batch. A, B, GO-MUON SVD with both loss implementations, clipped Lion, Muon, SOAP, Grokfast-EMA, OrthoGrad and AdamW. Check all mandatory baseline families before selecting the comparator. | 0–19 paired, five stress-test seeds to specify | 25,000 + 10,000 and a separate 50,000-step stress test | H1–H4 |
| S6-02 | Two layers, addition at 50% and 30% with batch size 512 plus 50% full batch. Separate permutation task with batch size 960. Vary learning rate, decay or cap and training share from 0.25 to 0.50. | 0–19 paired on addition, ten seeds for permutations | 15,000 + 10,000 for addition and 50,000 + 10,000 for permutations | H1, H5 and sensitivity. Define division replication separately before testing H5. |
| S7-01 | Optional alternatives including Scion and PSGD on both addition models, full batch and batch size 512 | 101–103 for screening, then independent confirmation | 15,000 + 10,000 | Exploratory comparison. Reserve new confirmation data if earlier outcomes inform selection. |

**Before confirmation.** Complete comparable screening of mandatory baselines, lock the single comparator per benchmark and resolve candidate B clipping under the amendment. Preserve the planned family of six paired contrasts and Holm correction. Specify handling of ties, non-finishers, the effect-size threshold, collapse denominators and confidence intervals before viewing new data. A signed-rank test alone cannot establish the registered minimum percentage improvement. Preserve failed attempts and reserve sensitivity sweeps for a separate analysis.

**Compute.** The [measured counters](generated/archive.md#recorded-resource-use) summarize past resource samples. They cannot establish a full job cost, a reliable remaining time or continuous utilization. The audit is CPU-only. New matched training and GPU timing are prospective work. Before launching long jobs add periodic, restartable snapshots and estimate costs from the actual corrected configuration.
