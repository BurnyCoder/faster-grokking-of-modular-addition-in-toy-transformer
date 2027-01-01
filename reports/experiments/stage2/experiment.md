# Stage 2 · Baselines and negative controls

For the [stock-loss repeat](../../reviews/2027-01-01-visuals.md), the same
seed did not reproduce qualification. Historical StableMax evaluation loss
is a softmax reference. See the [loss comparison](../../reviews/2027-01-01-methods.md).

The [one-layer pilot](../stage1/experiment.md) left open whether simpler methods could do as well. This stage screened optimizers and losses on the same modular addition task and seed, with separate budgets for the random-label control and some GO-MUON settings. Read the [raw records](../../../results/stage2/), [per-setting budgets](../../generated/configurations.md) and [lessons](learnings.md) alongside the table. Comparisons across budgets are conditional on follow-up length.

* **S2-01.** The [dataset builder](../../../src/fastgrok/data.py) samples independent uniform labels **with replacement**. A network that fits these training examples has no arithmetic rule to transfer. Held-out performance close to chance weakens the case for a simple answer leak. It cannot certify all code paths or measure contamination from repeated model selection.
* **S2-02.** AdamW, Lion, gradient transforms, Muon variants, SOAP, EGD and GO-MUON test alternatives to the pilot. Some comparisons also vary clipping, optimizer settings or matrix approximation. Stock cross-entropy, numerically stable cross-entropy and a loss computed on double-precision logits address numerical sensitivity.
* **S2-03.** [StableMax](https://arxiv.org/abs/2501.04697) changes the mapping from logits to probabilities, so its training loss belongs to a separate comparison.

![Stage 2 baseline and control outcomes](../../../assets/stage2_baselines_comparison.png)

## Recorded runs

<!-- AUTO:STAGE2_TABLE:START -->
| Run ID | Stage | Track | Task | Method | Seed | T_tr99 | T_s95 | T_f99 | T_s99 | W_s95 / W_s99 | Collapse episodes | Min Post-99 | Final Test | ms/step |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S2-01_ctrl_random_label_candA_s101` | `stage2` | `control` | random_label_nanda (p=113, 30%) | Control: Random-Label Anti-Leakage (Candidate A) | `101` | 40 | DNF | DNF | DNF | DNF / DNF | 0 | — | 1.09% | 49.59 |
| `S2-02_adamw_lr1e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101` | 280 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.35% | 11.33 |
| `S2-02_adamw_lr1e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=1e-3, wd=3.0) + log1p-CE | `101` | 310 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.35% | 11.07 |
| `S2-02_adamw_lr3e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=3e-3, wd=3.0) + log1p-CE | `101` | 180 | 3,100 | 3,100 | 3,100 | 34.53s / 34.53s | 0 | 99.66% | 100.00% | 12.33 |
| `S2-02_adamw_lr3e-3_wd5.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=3e-3, wd=5.0) + log1p-CE | `101` | 570 | DNF | 1,840 | DNF | DNF / DNF | 25 | 69.57% | 99.97% | 12.93 |
| `S2-02_adamw_rowclip_c4.0_lr3e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW + RowClip (c=4.0, init=None) + log1p-CE | `101` | 120 | DNF | DNF | DNF | DNF / DNF | 0 | — | 100.00% | 11.72 |
| `S2-02_adamw_rowclip_c4.0_lr3e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0, init=None) + log1p-CE | `101` | 180 | 2,450 | 2,450 | 2,450 | 27.91s / 27.91s | 0 | 99.52% | 100.00% | 12.33 |
| `S2-02_egd_rsvd36_lr1e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | EGD-RSVD (r=36) + AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101` | 210 | DNF | DNF | DNF | DNF / DNF | 0 | — | 1.32% | 57.41 |
| `S2-02_go_muon_pe5_noclip_lr0.08_wd0.25_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Go-MUON (PolarExp-5, K=4, no-clip) + log1p-CE | `101` | 40 | 560 | 630 | DNF | 29.22s / DNF | 0 | 97.04% | 98.81% | 50.17 |
| `S2-02_go_muon_svd_noclip_lr0.08_wd0.25_log1p_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Go-MUON (Exact SVD, K=4, no-clip) + log1p-CE | `101` | 40 | 480 | 540 | DNF | 41.71s / DNF | 0 | 98.34% | 99.42% | 83.84 |
| `S2-02_go_muon_svd_noclip_lr0.08_wd0.25_stockce_s101` | `stage2` | `control` | mod_add_nanda (p=113, 30%) | Control: Go-MUON (Exact SVD, K=4, no-clip) + stock fp32 CE | `101` | 40 | 440 | 510 | 510 | 38.93s / 45.30s | 0 | 99.09% | 99.68% | 81.28 |
| `S2-02_gradnorm_adamw_lr1e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Global gradient normalization + AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101` | 330 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.44% | 11.66 |
| `S2-02_gradnorm_adamw_lr3e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Global gradient normalization + AdamW (lr=3e-3, wd=3.0) + log1p-CE | `101` | 200 | 6,100 | 6,200 | 6,200 | 76.15s / 77.40s | 0 | 99.62% | 100.00% | 13.33 |
| `S2-02_grokfast_ema_lr1e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Grokfast-EMA (a=0.98, l=2.0) + AdamW (wd=1.0) + log1p-CE | `101` | 1,470 | DNF | DNF | DNF | DNF / DNF | 0 | — | 1.12% | 11.43 |
| `S2-02_grokfast_ema_lr3e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Grokfast-EMA (a=0.98, l=2.0) + AdamW (lr=3e-3, wd=3.0) + log1p-CE | `101` | 620 | DNF | DNF | DNF | DNF / DNF | 0 | — | 2.96% | 11.94 |
| `S2-02_lean5_lr0.04_wd0.2_alr4e-3_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Unit-scale Muon (Lean5 run ID, lr=0.04, wd=0.2) + log1p-CE | `101` | 70 | 2,800 | 3,000 | 3,000 | 70.05s / 74.88s | 0 | 99.38% | 100.00% | 24.78 |
| `S2-02_lion_noclip_lr3e-4_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Lion (no-clip, lr=3e-4, wd=1.0) + log1p-CE | `101` | 820 | DNF | DNF | DNF | DNF / DNF | 0 | — | 96.03% | 12.10 |
| `S2-02_lion_rowclip_c2.0_lr1e-3_wd0.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Lion + RowClip (c=2.0, init=None) + log1p-CE | `101` | 250 | DNF | 8,000 | DNF | DNF / DNF | 8 | 7.45% | 99.24% | 13.48 |
| `S2-02_lion_rowclip_c4.0_lr1e-3_wd0.1_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Lion + RowClip (c=4.0, lr=1e-3, wd=0.1, init=None) + log1p-CE | `101` | 250 | DNF | DNF | DNF | DNF / DNF | 0 | — | 99.02% | 12.54 |
| `S2-02_muon_ns5_lr0.02_wd0.1_alr1e-3_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Muon (NS-5, lr=0.02, wd=0.1, aux=1e-3) + log1p-CE | `101` | 90 | 6,300 | 6,600 | 6,600 | 155.98s / 163.30s | 0 | 99.07% | 100.00% | 24.87 |
| `S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_fp64ce_s101` | `stage2` | `control` | mod_add_nanda (p=113, 30%) | Control: Muon (PolarExp-5) + CE on float64-cast logits | `101` | 50 | 1,870 | 2,050 | 2,050 | 49.28s / 53.87s | 0 | 99.46% | 100.00% | 25.90 |
| `S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Muon (PolarExp-5, lr=0.04, wd=0.2, aux=4e-3) + log1p-CE | `101` | 50 | 2,100 | 2,200 | 2,200 | 56.88s / 59.59s | 0 | 99.02% | 100.00% | 26.26 |
| `S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_stockce_s101` | `stage2` | `control` | mod_add_nanda (p=113, 30%) | Control: Muon (PolarExp-5) + stock fp32 CE | `101` | 50 | DNF | 1,880 | DNF | DNF / DNF | 13 | 12.52% | 100.00% | 23.46 |
| `S2-02_orthograd_adamw_lr1e-2_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | OrthoGrad + AdamW (lr=1e-2, wd=0) + log1p-CE | `101` | 110 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.91% | 14.50 |
| `S2-02_orthograd_adamw_lr3e-3_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | OrthoGrad + AdamW (lr=3e-3, wd=0) + log1p-CE | `101` | 210 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.23% | 13.92 |
| `S2-02_orthograd_sgd_lr3e-2_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | OrthoGrad + SGD (lr=3e-2, wd=0) + log1p-CE | `101` | DNF | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.79% | 13.63 |
| `S2-02_soap_lr3e-3_wd0.5_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | SOAP (lr=3e-3, wd=0.5) + log1p-CE | `101` | 60 | 5,550 | 5,700 | 5,700 | 356.92s / 365.96s | 0 | 99.43% | 100.00% | 61.51 |
| `S2-03_stablemax_adamw_lr3e-3_wd0_s101` | `stage2` | `1B` | mod_add_nanda (p=113, 30%) | StableMax + AdamW (lr=3e-3, wd=0) | `101` | 440 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.29% | 10.75 |
<!-- AUTO:STAGE2_TABLE:END -->

## Descriptive results

<!-- AUTO:STAGE2_SUMMARY:START -->
Across 28 screening runs, 9 met their own sustained threshold. These runs differ in budget, objective and task. See the table for each outcome.
<!-- AUTO:STAGE2_SUMMARY:END -->

## What remains unresolved

Successful Muon and clipped AdamW settings show why the pilot alone was insufficient. Failures with some Grokfast-EMA, OrthoGrad, EGD and StableMax settings only constrain those choices. [Stage 3](../stage3/experiment.md) explores further settings and repeats selected configurations. It does not create an independent test of the ranking.

Two clipped settings first reached 99% after the search deadline. Their [late crossings](../../generated/verification.md) explain why high final accuracy can coexist with a missing first crossing in the table. Read collapse counts as subthreshold observations or consecutive episodes as labeled. They depend on the evaluation schedule. The [implementation review](../../reviews/technical-audit.md) explains why neither a favorable probe nor differences between cross-entropy trajectories identify a cause of collapse.

## Selected checkpoints

- [`BurnyCoder/fastgrok-s2-muon-pe5-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s2-muon-pe5-nanda1l-p113)
- [`BurnyCoder/fastgrok-s2-soap-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s2-soap-nanda1l-p113)
- [`BurnyCoder/fastgrok-s2-go-muon-noclip-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s2-go-muon-noclip-nanda1l-p113)
- [`BurnyCoder/fastgrok-s2-lion-rowclip-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s2-lion-rowclip-nanda1l-p113)
