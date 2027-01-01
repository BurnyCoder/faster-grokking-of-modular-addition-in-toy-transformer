# Independent scientific review · 1 January 2027

**Recommendation — major revision for a claim of superior grokking speed.** The
data support a narrower result about held-out accuracy in a development search.
On the complete addition comparisons the selected AngularMuown recipe reached
the start of the qualifying interval in fewer median updates and fewer recorded
training seconds than the selected Muon baseline. Muon used fewer training
seconds through verification. The direction of each difference survives
omitting any one matched seed **with selection fixed**. The clipped GO-MUON
recipe’s one-layer step comparison and two-layer time to onset can reverse.
See the [independently reconstructed contrasts and raw trajectories](../generated/january.md#sensitivity-to-individual-seeds).

**What survived scrutiny.** The screening results are worth preserving. The
[reconstruction](../../scripts/january.py) reads stage files and matching logs
directly. It recovers the first eligible crossing, sustained start, cumulative
training counter, verification and subsequent declines. The
[independent forward pass](../../scripts/january_scores.py) rebuilds attention,
token layouts, answers, splits and final decisions from selected raw tensors.
It uses double precision and direct Euclidean distances for Harmonic models.
The [verification results](../generated/january.md) give the coverage, individual
control results and tolerances. The input list was [fixed before scoring](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer/commit/00189e0).
The investigation was retrospective. Earlier reviews, their model selections
and their conclusions were excluded from the reconstruction.

## What could invalidate an interpretation?

1. **Selection and missing comparisons.** The same seeds determine which settings
   advance and how the resulting configurations rank. The [optimizer review](2027-01-01-optimizers.md)
   traces choices that preceded grid amendments and settings without matched
   repeats. The pilot has an [earlier attempt](../../logs/S1-01_candA_go_muon_pe5_rowclip_s101_20261230_170328.log)
   under the same ID. The [Harmonic history](../experiments/stage3/experiment.md)
   includes replaced attempts. Count the retained summaries once and disclose
   these attempts separately. Selection makes a reported minimum optimistic
   in expectation under noisy search [as discussed by Cawley and Talbot](https://jmlr.org/papers/v11/cawley10a.html).
   No choice of error bar removes this dependence.
2. **How often a drop could be seen.** A verified interval concerns recorded
   evaluations only. Regular checkpoints were present, but extra evaluations
   depended on training behavior and execution mode. The full-batch trigger
   used cached predictions and the minibatch regime lacked an equivalent
   trigger. Harmonic monitoring could combine different parameter states.
   The [fixed-history sensitivity analysis](../generated/january.md#effect-of-observation-frequency)
   removes off-schedule checks except the last observation. Some failures then look
   successful. This is a post hoc demonstration of dependence on observation
   frequency. The trajectories could themselves have stopped earlier under a
   different rule. Neither analysis rules out unobserved short drops. Compare
   [Janati et al., §4.4](https://arxiv.org/pdf/2608.07436v2#page=4).
3. **Different interventions.** The two-layer residual path, embedding and
   readout treatment, optimizer scaling and clipping sets matter. The
   [architecture comparison](2027-01-01-methods.md) and
   [optimizer equations and controls](2027-01-01-optimizers.md) distinguish
   a valid local variant from an upstream replication. In particular, changing
   the optimizer can change effective shrinkage at the same nominal rate and
   decay. No direct component effect follows from the headline comparison.
4. **Leakage and proxy optimization.** The model sees ordered operands and
   symbols. The label in a formatted prompt was appended for reporting.
   The [example tests](../../tests/test_january.py) independently reconstruct the
   partitions, inputs and labels. The
   [random-label control](../../results/stage2/S2-01_ctrl_random_label_candA_s101.json)
   fits training examples but performs near chance on unseen examples. Reversed
   operands can cross the split. [Testing both unseen orders](../generated/january.md#independent-predictions-and-swaps)
   shows that reverse lookup alone cannot explain the selected models' high
   scores. This concerns interpolation within one finite operation table.
   Hyperparameter choice and the adaptive frequency prefix use held-out
   outcomes. Those outcomes are development evidence.
5. **Reliability and incentives.** No direct answer input, suppression of the
   [numerical failure](../../results/stage3/S3-00_base_orthograd_sgd_lr0.1_mom0.9_s101.json)
   in the failure count, or fabricated qualifying window was found. The
   [original stock-loss run](../../results/stage2/S2-02_go_muon_svd_noclip_lr0.08_wd0.25_stockce_s101.json)
   and [repeat](../../results/stage3/S3-00_diag_go_muon_svd_stockce_centered_s101.json)
   disagree on qualification despite a shared seed and learning settings.
   The disagreement cannot identify its cause. Reusing the seed does not prove
   identical execution or provide a new independent observation. The records
   cannot rule out every unlogged attempt or reveal intent.

## Registered decisions

Apply the [original conditions and amendments](../preregistration.md) separately.
Missing required evidence leaves a claim open. An observed contradiction to a
narrower claim still matters.

| Claim | Decision from the archive | Discriminating evidence still needed |
|---|---|---|
| H1, algorithmic superiority | Unconfirmed. The [complete screens](../generated/january.md) use development seeds. The [lower-data comparison](../generated/stage4_power30_table.md) is incomplete. | Lock both candidates and the eligible baseline per benchmark before fresh paired confirmation. Test the registered effect, multiplicity and collapse rules together. |
| H2, prevention of collapse | Unresolved. Short, uneven follow-up and the [repeat disagreement](2027-01-01-visuals.md) preclude a causal cure claim. | Pair stock and accurate loss at fixed clipping, then vary clipping at fixed loss. Include time to first crossing, runs never at risk, the full follow-up and stress tests. |
| H3a, polar approximation | Untested as specified. Training counters include other work inside the update loop. | Match optimizer, implementation, warm-up, hardware and stopping rule. Vary only the polar routine and report step cost and qualifying steps. |
| H3b, system speed | Untested as specified. Neither clock in the [sensitivity table](../generated/january.md) is an end-to-end systems benchmark. | Compare the specified execution paths on the same updates, measure synchronization and compilation separately, and include repeated end-to-end runs. |
| H4, proposed mechanism | Descriptive support for structured score tables only. A high diagonal power share and swap consistency can coexist with [poor accuracy](../generated/january.md#independent-predictions-and-swaps). | Align gradients and weights at the same step, compare frequency trajectories to memorization controls and use held-out interventions. The negative example refutes sufficiency of the diagnostic, not the full temporal hypothesis. |
| H5, other tasks | Incomplete. The [spherical control](../generated/stage4_s5_table.md) contradicts failure on every seed. [Division](../generated/stage4_moddiv_table.md) is order-sensitive, not a second non-abelian group operation. | Use the registered tuned AdamW comparator, budgets, reliability criterion and matched seeds. Retraining on a new operation tests the recipe across tasks, not transfer of a trained network. |
| H6, necessary components | Unresolved. [Clipping contrasts](2027-01-01-optimizers.md#can-the-comparisons-isolate-clipping) differ in coverage. The selected B omits clipping. | Run matched removals, including controls for effective step size and shrinkage, then confirm retained components independently. |

## Statistical and mathematical checks

- **Unit of analysis.** The unit is a paired training seed. Evaluation rows
  within a trajectory and operand pairs within a split are dependent. Report
  individual paired outcomes and failure counts. [Paper §8](../paper.pdf#page=8)
  calculates the exact sign probability and binomial interval under a hypothetical
  fixed comparison. Those bounds illustrate poor precision even before selection.
  Leave-one-out changes measure fragility, not sampling uncertainty.
- **Decision rules.** The [signed-rank test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html)
  uses the ranks and signs of paired differences. Its symmetry assumption and
  null differ from a ratio of marginal medians. A significant difference from
  zero does not establish a lower confidence bound at the registered minimum
  improvement. Keep the registered test, report the ratio and specify uncertainty
  for it before confirmation. Predefine ties, zero differences, censoring,
  failure penalties and the family for Holm correction. A penalty in steps is
  meaningless in seconds. Use a common horizon for restricted means.
- **Paired failure outcomes.** Fisher's independent-group comparison does not
  exploit the matched seeds. Preserve the registered result as labeled and
  prospectively add an [exact McNemar comparison](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html)
  of discordant pairs. Conditioning on crossing can select different seeds by arm.
  Show crossing and retention jointly, with all eligible runs in the denominator,
  as well as a clearly conditional collapse rate.
- **Fourier check.** For centered numeric logits $Z(a,b,c)$, subtracting each
  class's average over inputs removes the constant term. Let $M(s,c)$ be the
  mean of $Z$ over the pairs with sum $s$ modulo $p$. Each sum has $p$ pairs.
  Orthogonal projection onto functions of the sum has power fraction
  $p\sum_{s,c}M(s,c)^2/\sum_{a,b,c}Z(a,b,c)^2$. Substituting $s=a+b$ into the
  Fourier basis gives the diagonal modes $(k,k)$. This calculation tests the
  historical numeric-class statistic. A shared shift of all logits at one
  input leaves argmax unchanged and can change that statistic. It is not a
  circuit intervention. Compare [Nanda et al. §5](https://arxiv.org/pdf/2301.05217#page=8)
  and [Janati et al. Appendix K](https://arxiv.org/pdf/2608.07436v2#page=33).

## Handoff for retraining

1. Preserve the historical IDs, files and checkpoints. Use a separate run namespace.
   Choose one reference architecture per replication and verify the residual
   path, positions, parameterization, initialization and logits against the
   upstream code. Run **all arms** again for any architecture change.
2. Freeze identical starting tensors, data order and splits within seed. Save
   their hashes and code revisions. Match search exposure and fill missing
   baselines before selection. Resolve the conflicting fresh-seed provisions
   of registration §§5–6 and lock candidate B’s clipping choice before opening
   the confirmation block. Add an unordered-pair split as a distinct sensitivity test.
3. Validate complete post-update monitoring, finite-loss handling and restart
   equivalence. Retain all attempts. Use the same sampling schedule, common
   confirmation window and full follow-up across arms. Record separate counters
   for training, evaluation and diagnostics. Do not mix corrected runs with the
   [original screening matrix](../runs.md).
4. Publish the exact [remaining comparisons](../runs.md#future-experiments),
   analyses and code before fresh runs. Record the hardware timing experiment
   separately. The January audit used CPU only and supplied no replacement training.

The [reproduction guide](../../docs/reproduction.md), [visual review](2027-01-01-visuals.md)
and [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist) document
the reproducibility and reporting criteria. Original logs and stage JSON remain
historical evidence, including known limitations of their labels and nonfinite entries.
