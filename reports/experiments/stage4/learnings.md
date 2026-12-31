# Lessons from additional tasks and initializations

[Stage 4 tables](experiment.md) · [Per-seed settings](../../generated/configurations.md) · [Training and architectural limitations](../../reviews/technical-audit.md)

## Which setting transferred?

The high auxiliary learning rate used in one-layer screening was risky in some two-layer minibatch settings. Several competitive settings used a lower auxiliary rate. Depth, modulus, data fraction, batch size, normalization and decay also vary across comparisons. Test necessity by varying only the auxiliary rate in each architecture. Likewise, the clipped GO-MUON result at half the training table warrants a direct clipping experiment across otherwise matched normalization choices. Equal threshold steps with and without clipping in one AngularMuown trial do not imply identical weight trajectories.

With less training data, candidate A's first crossing preceded a much later sustained start on the available seeds. Candidate B qualified earlier on those paired runs. Disabling angular decay with all other settings held fixed would test the schedule explanation. The partial sample cannot establish it. Treat a missing seed as missing and a non-finisher as censored at the search limit. Interpolating a finite success with an arbitrary failure penalty does not yield an observed median event time.

## Controls can contradict the preferred explanation

Both candidates qualified on modular division and permutation composition after training on those tasks. The rigid spherical permutation control also succeeded on one seed. The observations exclude a universal failure claim. They leave the registered generalization hypothesis open.

The local Track 2B treatment favored Muon over AngularMuown on sustained performance. The latter crossed early and then lost accuracy. Track 2A likewise shows the gap between early crossing and sustained success for Lion with row clipping. Keep both negative results visible. The random orthogonal control disrupts the relation between gradients and updates. Its failure alone cannot identify the contribution of the polar approximation.

## Next comparison

An upstream replication must change the historical two-layer residual path and attention initialization, align the clipping set and separately test scaling only the token and position embeddings. See the [implementation handoff](../../reviews/technical-audit.md#systems-resumption-and-handoff). Retrain all compared arms under a common monitoring rule. The current checkpoints preserve the local implementations.
