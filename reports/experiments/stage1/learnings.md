# Pilot lessons

[Experiment and original logs](experiment.md) · [Trajectory](../../../results/stage1/S1-01_candA_go_muon_pe5_rowclip_s101.json) · [Implementation review](../../reviews/technical-audit.md)

## Tuning and the threshold

The early run ended below the held-out target. The later one changed clipping, weight decay and the auxiliary optimizer together. Informal intermediate tuning did not yield an independent archive of trials. Treat the choice as informed by seed 101. Neither the required cap nor a law relating final weight norms to decay follows from this comparison. Under decoupled decay the updated weight is $(1-\eta\lambda)W-\eta U$. Its squared norm also depends on the inner product of $W$ and $U$, which varies during training.

The completed run reached the threshold but small subsequent shortfalls prevented qualification. Monitoring first crossing alone would change the verdict. The next comparison needs the same training split, horizon, observation policy and budget on both sides. Retain the lower threshold as a secondary outcome.

## Precision and measurement

The pilot summary paired a gradient left by the last update with the updated weights. Use the pre-update gradient and weights in the final diagnostic row to interpret their cosine. The [code and record comparison](../../reviews/monitoring-fidelity.md) explains the discrepancy.

The [optimizer](../../../src/fastgrok/optimizers.py) forms scale-normalized Gram matrices in float32, then uses float64 for shrinkage and batched eigendecomposition. The explicit state loader preserves the double-precision running factor. Casting after matrix multiplication cannot recover rounding in the product. Small eigenproblems can move to CPU. A formal comparison requires matching the numerical path, accounting for transfers and recording repeated timings. Earlier informal timing ratios lack a reproducible benchmark.

The [cross-entropy implementation](../../../src/fastgrok/losses.py) protects small loss values from cancellation. Rounded stock-loss diagnostics on a training subset do not measure the update actually made by this run. Compare stock and stable gradients on identical saved logits against a higher-precision reference before attributing late dips to precision.

A broad frequency spectrum is possible at initialization. Compare changes in task-aligned power against initialization and a shuffled-input control. Neither a large effective frequency count nor accurate final predictions alone establishes a Fourier circuit. See [Nanda et al.](https://arxiv.org/abs/2301.05217).
