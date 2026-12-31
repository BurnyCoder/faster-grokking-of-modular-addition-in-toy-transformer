# How quickly do toy transformers learn modular addition?

Across screening seeds 101, 102, 103, the one-layer AngularMuown variant reached sustained 99% held-out accuracy in a median of 450 updates, versus 1,190 for Muon and 1,440 for the clipped Go-MUON variant. In the two-layer model trained on half the table, clipped Go-MUON took fewer updates than AngularMuown (160 versus 260) but more recorded training seconds to onset (24.01 versus 11.56).

A sustained crossing requires every recorded evaluation for the next 5,000 updates to stay at or above 99% in these comparisons. A first crossing can disappear. Of 269 archived summaries across all tasks and budgets, 241 reached 99% by the deadline and 171 met their configured retention rule. 56 runs had an observed drop below 95% after a first 99% crossing.

The same seeds informed selection and evaluation. Historical monitoring could miss brief failures and the two-layer model differs from the original Power and Grokfast implementations. The registered confirmation, causal and systems claims remain unresolved.

Read the [paper](paper.pdf), [registered criteria](preregistration.md), [reconstructed run index](../docs/data/audit.json), [technical review](reviews/technical-audit.md) and [reproduction guide](../docs/reproduction.md).
