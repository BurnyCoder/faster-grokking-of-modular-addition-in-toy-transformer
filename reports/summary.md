# How quickly do toy transformers learn modular addition?

Across screening seeds 101, 102, 103, the one-layer AngularMuown variant reached sustained 99% held-out accuracy in a median of 450 updates, versus 1,190 for Muon and 1,440 for the clipped Go-MUON variant. In the two-layer model trained on half the table, clipped Go-MUON took fewer updates than AngularMuown (160 versus 260) but more recorded training seconds to onset (24.01 versus 11.56).

On one layer, median training seconds to the start favored AngularMuown (14.29 versus 31.99 for Muon). Through verification the order reversed (174.54 versus 163.23). Both counters exclude separate evaluation and diagnostic work. See [verification times and late crossings](generated/verification.md).

A sustained crossing requires every recorded evaluation for the next 5,000 updates to stay at or above 99% in these comparisons. A first crossing can disappear. Of 269 archived summaries across all tasks and budgets, 241 reached 99% by the deadline and 171 met their configured retention rule. 56 runs had an observed drop below 95% after a first 99% crossing. OrthoGrad + SGD (rate 0.1, seed 101) recorded NaN on both losses from step 960. This numerical failure invalidates its final predictions. [Failed run](../results/stage3/S3-00_base_orthograd_sgd_lr0.1_mom0.9_s101.json).

The [archived CPU check](../results/audit/endpoints.json) covered 16 splits and 43 saved checkpoints. See [the checkpoint ledger](generated/endpoints.md) and [paper §8.3](paper.pdf#page=8) for accuracy on inputs whose reversal was also held out and the [paired comparisons](generated/paired.md) for seed-level uncertainty. The [historical selective check](reviews/method-fidelity.md) addressed final Harmonic decisions. The [monitoring check](generated/monitoring.md) distinguishes valid observations from logged rows.

A [post hoc Fourier check](../results/audit/fourier.json) added frequency pairs in order of decreasing power, testing projected accuracy after each addition with numeric classes and the full vocabulary. All 39 saved addition checkpoints agreed with the archive on whether any prefix reached 95% and, in the 38 that did, the first such length (K95). In 1 case (Grokfast), accuracy fell from 95.22% at 44 pairs to 94.31% at 45. The pass criterion is therefore nonmonotone, so binary search can miss the first pass. Intermediate training states remain unchecked.

The same seeds informed selection and evaluation. Historical monitoring could miss brief failures and the two-layer model differs from the original Power and Grokfast implementations. The registered confirmation, causal and systems claims remain unresolved.

The [independent CPU review](reviews/2027-01-01-independent.md) reconstructed the histories and tested the sensitivity of the addition rankings to each seed. See [the evidence](generated/january.md) for agreement on selected final predictions and a high-power, low-accuracy counterexample.

Read the [paper](paper.pdf), [registered criteria](preregistration.md), [reconstructed run index](../docs/data/audit.json), [technical review](reviews/technical-audit.md) and [reproduction guide](../docs/reproduction.md).
