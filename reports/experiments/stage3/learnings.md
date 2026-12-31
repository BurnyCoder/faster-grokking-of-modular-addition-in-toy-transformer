# Lessons from configuration selection

[Stage 3 tables](experiment.md) · [Per-seed settings](../../generated/configurations.md) · [Implementation and source comparison](../../reviews/technical-audit.md)

## Preserve alternatives and distinguish components

AngularMuown was promising relative to the selected Muon reference. Muon, SOAP and clipped AdamW also qualified on selected triplets. The one-layer GO-MUON result depended on the setting. The two selected clipped and unclipped triplets differ in weight decay. On seed 101, the corresponding single-seed comparison at fixed decay favored clipping at 0.25 and the opposite ordering at 0.20. Repeat the crossed design before attributing the result to clipping alone.

The local [C-Muon update](../../../src/fastgrok/optimizers.py) removes entries whose signs disagree with the gradient, scales by the reciprocal retained fraction with a floor and applies separate decoupled decay. Masking changes update magnitude. Compare against both an unrescaled mask and a matched Frobenius norm. A learning-rate sweep alone leaves that distinction unresolved. Separately vary the angular schedule and radial optimizer for AngularMuown.

## Score functions and mechanisms

The [Harmonic run with exponent 2](../../../results/stage3/S3-02_track1b_cmuon_harmonic_n2_s101.json) crossed early but failed the sustained criterion. [Prediction](../../../src/fastgrok/losses.py) must choose the nearest class prototype by Euclidean distance. Maximizing a dot product ignores class-dependent prototype norms. Keep [earlier logs](../../generated/archive.md#replication-and-missing-evidence) separate. The StableMax and R2G comparisons also change the training objective, so avoid pooling them into the ordinary cross-entropy ranking.

Different selected settings showed different spectral concentrations. Adding a common class offset leaves decisions invariant while changing uncentered energy. Centering reduces this ambiguity but does not establish a causal algorithm. A predeclared frequency intervention with matched random removals would be stronger. Historical estimates of the minimum number of modes from binary search also assume monotone accuracy under restoration. That assumption need not hold.

The [stock-loss repeat](../../generated/archive.md#replication-and-missing-evidence) changed outcome. Equal threshold steps in another higher-precision comparison cannot establish gradient equality. Estimate variation across reruns and compare the two losses directly on common logits. Record software versions and deterministic settings as recommended by [PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html).
