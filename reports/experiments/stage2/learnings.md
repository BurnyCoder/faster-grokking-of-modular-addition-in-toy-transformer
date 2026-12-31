# Lessons from single-seed comparisons

[Experiment](experiment.md) · [Configuration table](../../generated/configurations.md) · [Implementation review](../../reviews/technical-audit.md)

## Why baseline tuning matters

At decay 3, changing the AdamW learning rate from [0.001](../../../results/stage2/S2-02_adamw_lr1e-3_wd3.0_s101.json) to [0.003](../../../results/stage2/S2-02_adamw_lr3e-3_wd3.0_s101.json) changed the sustained outcome on the pilot seed. The latter setting also produced non-finishers in the next stage. Clipped AdamW and Muon therefore deserved further tuning and replication. The comparison between Muon using Newton–Schulz iterations and Polar Express changed other settings too. Estimating the effect of the polynomial alone requires a matched intervention.

At [higher AdamW decay](../../../results/stage2/S2-02_adamw_lr3e-3_wd5.0_s101.json) the ordinary head could fail while a fitted linear probe predicted held-out labels well. This suggests information was accessible to a different decoder. It leaves open when or why the original prediction failed. Test this by fitting decoders on training examples only, then evaluating fixed representations and swaps at aligned checkpoints.

## Interpreting controls

The [random-label run](../../../results/stage2/S2-01_ctrl_random_label_candA_s101.json) separates train-set fitting from arithmetic transfer on this split. It cannot certify absence of leakage elsewhere. Single-seed failures for Grokfast-EMA, gradient normalization, OrthoGrad, EGD and StableMax motivated additional settings in [Stage 3](../stage3/experiment.md).

The recorded stock-loss Muon trajectory and the stable-loss trajectory had different failure patterns. The [GO-MUON SVD repeat](../../generated/archive.md#replication-and-missing-evidence) shows why even identical nominal settings warrant independent repeats. A shift shared by all class scores can change raw Fourier energy while leaving softmax probabilities unchanged. Center logits over classes before interpreting frequency changes. Prespecify the comparison window and evaluate both treatments on common observations.
