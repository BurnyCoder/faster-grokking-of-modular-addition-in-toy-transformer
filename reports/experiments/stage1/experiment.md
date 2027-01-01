# Stage 1 · Single-seed pilot of candidate A

The [independent terminal check](../../generated/january.md#independent-predictions-and-swaps)
verified the final correct count. The pilot still missed the sustained target.

[Run record](../../../results/stage1/S1-01_candA_go_muon_pe5_rowclip_s101.json) · [Earlier log](../../../logs/S1-01_candA_go_muon_pe5_rowclip_s101_20261230_170328.log) · [Completed log](../../../logs/S1-01_candA_go_muon_pe5_rowclip_s101_20261230_175109.log) · [Checkpoint](https://huggingface.co/BurnyCoder/fastgrok-s1-01-candA-go-muon-nanda1l-p113) · [Lessons](learnings.md)

## Question and design

Could candidate A first fit a subset of a modular addition table and then maintain high accuracy on the rest? This pilot used seed 101, full-batch updates and a random 30% of ordered pairs for $(a+b)\bmod 113$. Reversing the inputs preserves the answer and may cross the split. The bias-free [one-layer model](../../../src/fastgrok/models.py) has four attention heads, width 128, a 512-unit ReLU hidden layer and no layer normalization. See [Nanda et al.](https://arxiv.org/abs/2301.05217) and [the reference implementation](https://github.com/Na00s/muon-grokking/blob/dea578ef15658f08e967854241d9f440c8dbdfb2/model.py).

The earlier attempt under the same ID ended without a separate result JSON. Its row norm cap, matrix weight decay, auxiliary learning rate and auxiliary decay were 1.75, 0.05, 0.001 and 0.1. The completed run changed them together to 4, 0.25, 0.004 and 0.8. The wider search followed observation of this seed. Preserve both logs as evidence of selection and treat the completed run as exploratory under the [amended protocol](../../preregistration.md).

The completed run used the local [GO-MUON variant](../../reviews/technical-audit.md), learning rate 0.08, momentum 0.8, preconditioner refresh every four steps and five [Polar Express](https://arxiv.org/abs/2505.16932) iterations. Auxiliary AdamW updated the embedding and readout parameters. The objective was ordinary cross-entropy evaluated with a [numerically stable formula](../../../src/fastgrok/losses.py). The search and verification windows were each 5,000 updates. See the [full settings](../../generated/configurations.md).

![Pilot accuracy and diagnostic traces](../../../assets/stage1_pilot_diagnostics.png)

## Recorded outcomes

<!-- AUTO:STAGE1_SUMMARY:START -->
The pilot first reached 99% at 1460 updates. The sustained result was DNF. Its training accuracy reached 99% at 40 updates.
<!-- AUTO:STAGE1_SUMMARY:END -->

## Examples from the saved evaluations

These are illustrative examples drawn from the same held-out split used for screening. The full trajectory determines threshold crossings.

<!-- AUTO:STAGE1_SAMPLES:START -->
| Input Prompt | Model Prediction | Ground Truth | Top-1 Prob | Match |
| :--- | :---: | :---: | :---: | :---: |
| `41 + 81 (mod 113)` | `9` | `9` | `>0.9999` | OK |
| `16 + 33 (mod 113)` | `49` | `49` | `>0.9999` | OK |
| `94 + 13 (mod 113)` | `107` | `107` | `>0.9999` | OK |
| `39 + 21 (mod 113)` | `60` | `60` | `>0.9999` | OK |
| `45 + 18 (mod 113)` | `63` | `63` | `>0.9999` | OK |
| `29 + 41 (mod 113)` | `70` | `70` | `>0.9999` | OK |
<!-- AUTO:STAGE1_SAMPLES:END -->

## Interpretation and resources

The run reached 99% held-out accuracy and sustained 95%. It failed the sustained 99% criterion even without a recorded fall below 95% after crossing. Small dips suffice. A single trajectory cannot identify which design choice mattered. See the [metric definitions](../experiments.md#reading-the-results), [monitoring limitations](../../reviews/monitoring-fidelity.md) and [recorded resource use](../../generated/archive.md#recorded-resource-use).
