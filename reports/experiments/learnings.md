# What the screening experiments teach us

**Different checks answer different questions.** The
[January measurements](../generated/january.md) show that a model can
give the same answer in either operand order, place much of its score
variation on frequencies associated with addition, and still give the
wrong answer. A diagnostic of structure cannot replace prediction accuracy.
Omitting individual seeds can also change the ranking of A relative to
Muon. Keep the paired observations alongside each summary.

[All experiments and definitions](experiments.md) · [Archive checks](../generated/archive.md) · [Per-configuration outcomes](../generated/configurations.md) · [Proposed runs](../runs.md)

## Which conclusions survive?

The [independent comparison](../generated/verification.md) shows why the time of a threshold crossing and the time a researcher can establish retention answer different questions. On one layer, AngularMuown had a lower median training counter than Muon at onset and a higher one through verification. Neither counter measures total elapsed time. The [hypothesis review](../reviews/record-verification.md#registered-questions) explains what remains unresolved.

* [The pilot](stage1/learnings.md) crossed the target but failed the sustained criterion. A threshold crossing alone is weak evidence of a stable solution. A later qualifying window can also follow a collapse.
* [Single-seed baseline tuning](stage2/learnings.md) changed the result for ordinary AdamW. An independent sample is needed to evaluate settings selected on these data. Independent random labels provided a useful limited control.
* [Candidate selection](stage3/learnings.md) identified AngularMuown as a promising one-layer configuration. One nominal replication of GO-MUON SVD with stock cross-entropy changed from success to failure. Neither identical seeds nor equal rounded scores imply identical training dynamics.
* [Transfer experiments](stage4/learnings.md) changed the ranking across initialization, data fraction and measurement. The local two-layer architecture and scaling treatment differ from the external references. The extra arithmetic and permutation problems required independent training. They do not measure zero-shot transfer.

## What evidence would change the interpretation?

[Power et al.](https://arxiv.org/abs/2201.02177) motivate distinguishing delayed generalization from quick learning. Plot train and held-out trajectories, report lag, keep failures in the denominator and compare paired seeds under common observation rules. Verify that settings with a speed advantage also meet the stability requirement. A reduction in updates can coexist with slower elapsed training.

[Nanda et al.](https://arxiv.org/abs/2301.05217) motivate tests of computational mechanisms. Spectra and linear probes are useful observations. To distinguish an arithmetic circuit from another correlated representation, intervene on prespecified frequencies, include matched random interventions and measure changes on held-out examples. Likewise, compare stable and stock cross-entropy with common states and controls before attributing failures to loss precision.

The [independent implementation review](../reviews/technical-audit.md) identifies monitoring gaps, differences from upstream optimizers and missing resumption state. Preserve the historical observations. Apply fixes prospectively, register the new analysis and report every attempted run under a unique identifier.
