# Independent verification plan · 1 January 2027

The [source snapshot](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer/tree/ace3fea0be72f1f65f2201706ac869e24227dc7d)
already contains results. This is a retrospective audit. The original
[registration](preregistration.md) and its amendments remain unchanged.

## What would change the conclusions?

Reconstruct both 95% and 99% starts from every raw stage history before using
published summaries. Require an in-budget crossing, an observed follow-up
through the full configured horizon and no subthreshold check inside the closed
interval. Identify late crossings, missing checks, failed attempts, numerical
failures, declines below 95% after an eligible 99% crossing and early stops.
Keep the first eligible crossing, qualifying start, verification time and final
prediction separate. Contrast recorded evidence with the registered schedule.
No interpolation. If a recomputation changes a ranking or eligibility, correct
the affected claims and retain both estimates with their definitions.

Compare runs sharing an actual task, architecture, split and seed. Report the
full paired observations, medians and sensitivity to omitting a seed, including
non-finishers. Check whether tuning, unmatched budgets or varying comparison
sets preclude inference. Evaluate H1–H6 against their own requirements. Missing
comparisons cannot falsify a hypothesis. Do not select a new winner or report
confirmatory significance from these exploratory data. See [selection bias](https://jmlr.org/papers/v11/cawley10a.html)
and the [NeurIPS reporting guidance](https://neurips.cc/public/guides/PaperChecklist).

## Selected checkpoints

Freeze [run names, splits and weight digests](../results/2027-01-01/selection.json)
before loading tensors. Use CPU PyTorch only. Choose the retained one-layer
headline recipes on seed 101, SOAP and a nearby Muon setting, the pilot,
the paired unclipped GO-MUON control and both Harmonic variants. Check the
complete retained two-layer 50% triplet on seed 102, both retained 30% recipes
and one non-addition model for each task. Missing weights remain missing.
The nearby Muon setting is not the selected one-layer baseline.

Rebuild inputs, labels, splits and forward passes separately from the training
code. Require exact agreement on integer final train/test counts, saved example
labels and predictions. Compare addition power in the nonconstant diagonal
Fourier modes against an independent projection by sum, allowing absolute
error up to 0.00001 on the historical class set. Report accuracy where
neither input order was trained and check how often swapping unseen operands
changes the prediction. Report discrepancies without replacing runs. Preserve
the full historical record and keep any follow-up checks separately labeled.
Stop after the fixed list. No GPU, new training, or extrapolation to unsaved
states, fresh seeds or hardware timing.
