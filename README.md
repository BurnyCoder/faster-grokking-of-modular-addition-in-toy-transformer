# Faster Grokking of Modular Addition in Toy Transformers

[Paper](reports/paper.pdf) · [Interactive results](https://burnycoder.github.io/faster-grokking-of-modular-addition-in-toy-transformer/) · [Independent review](reports/reviews/record-verification.md) · [Reproduce the study](docs/reproduction.md) · [Models](https://huggingface.co/collections/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformers-6b353ef13619b5aadca30a77)

## Did our recipes beat the baselines?

**Recipe B needed fewer median updates than the selected [Muon baseline](https://github.com/KellerJordan/Muon) in both complete addition comparisons.** Recipe A needed more than Muon on one layer and the fewest of the three on two layers. On one layer, [Vyas et al.’s SOAP baseline](https://arxiv.org/abs/2409.11321) also placed [between our two recipes](#selected-screening-triplets-on-one-layer-addition) in median updates.

**In recorded training seconds, B reached the start of the qualifying interval soonest in both comparisons. Muon finished verification soonest.** These medians exclude separate evaluation and diagnostic work. The [seed sensitivity check](reports/generated/january.md#sensitivity-to-individual-seeds) shows that the direction of B’s comparisons with Muon survives dropping any one seed. A’s one-layer update comparison changes direction when one seed is omitted.

> **↓ Lower is better** for steps and seconds to target, loss, failure rate and collapse rate.<br>
> **↑ Higher is better** for held-out accuracy and the share of runs that meet the target.<br>
> **No preferred direction** for training settings, seed numbers or Fourier power measurements.

<!-- AUTO:ADDITION_SUMMARY:START -->
| Addition · training share | Median (↓ lower is better) | Our recipe A | Our recipe B | Muon (prior baseline) |
|---|---|---:|---:|---:|
| One layer · 30% | Updates to sustained 99% | 1,440 (21% more) | **450 (62% fewer)** | 1,190 |
| One layer · 30% | Seconds to that update | 75.90 | **14.29** | 31.99 |
| One layer · 30% | Seconds through verification | 328.00 | 174.54 | **163.23** |
| Two layers · 50% | Updates to sustained 99% | **160 (75% fewer)** | 260 (60% fewer) | 650 |
| Two layers · 50% | Seconds to that update | 24.01 | **11.56** | 24.17 |
| Two layers · 50% | Seconds through verification | 476.44 | 246.26 | **211.36** |

Verification required at least 99% accuracy at every check for another **5,000 updates**.
<!-- AUTO:ADDITION_SUMMARY:END -->

**How to read the table.** Bold marks the lowest (best) median in each row. Percentages in parentheses show the change in [median updates](reports/generated/paired.md#trace-each-comparison) against the selected Muon baseline (prior work). **Fewer updates are better. More are worse.** [Training seconds](reports/generated/verification.md) exclude evaluation and diagnostics.

**Screening only.** We tuned and compared settings on the same three seeds. [Independent confirmation is pending](reports/runs.md#future-experiments).

**What needs new training?** The two-layer model uses a different residual connection from the published reference models. Historical runs also used different rules for detecting drops. [A matched rerun](reports/reviews/2027-01-01-independent.md#handoff-for-retraining) is needed for direct replication, stability and speed claims. The [January review](reports/reviews/2027-01-01-independent.md) evaluates each registered hypothesis separately.

<!-- AUTO:JANUARY:START -->
**[Independent CPU check](reports/generated/january.md#independent-predictions-and-swaps).** The final correct counts matched for all 15 selected models. The Fourier check also shows why a pattern in the scores can be misleading. For the Harmonic model with exponent one, 93.3% of score variation followed the modular sum, yet only 25.1% of held-out answers were correct. Swapping the operands changed its answer for 0 of 3,094 pairs with both orders unseen. It got both orders right for only 759 pairs.
<!-- AUTO:JANUARY:END -->

**Incomplete comparison.** On [two layers with 30% of the table](reports/generated/stage4_power30_table.md), each of our recipes qualified on both available seeds. The Muon baseline (prior work) qualified on only one, so we withhold its median.

### Which parts are ours?

**We designed and tested the recipes.** The optimizers, clipping rule and loss calculation come from prior work.

- **Our recipe A** adapts [Che’s GO-MUON](https://arxiv.org/abs/2608.09763) and adds [Volchkov and Rivlin’s per-row weight clipping](https://github.com/NiftyliuS/cliptogrok).
- **Our recipe B** adapts [Hübler et al.’s AngularMuown](https://arxiv.org/abs/2606.23637). We selected the version without clipping.
- **Prior baseline** means an existing method run here with local settings. The selected [Muon baseline by Jordan et al.](https://github.com/KellerJordan/Muon) and both our recipes use [Amsel et al.’s Polar Express](https://arxiv.org/abs/2505.16932) (PE5) and [prior cancellation-resistant cross-entropy](https://arxiv.org/abs/2610.31642) (`log1p`-CE, also studied by [Janati et al.](https://arxiv.org/abs/2608.07436)). [Implementation differences](reports/reviews/method-fidelity.md#comparisons-requiring-new-training) matter when comparing to other papers.

### What did the models learn?

Imagine teaching a small network clock arithmetic using only part of the addition table. It may fit the examples it saw long before it can answer new questions. This delay is called [grokking](https://arxiv.org/abs/2201.02177). We measured how soon it got at least 99% of unseen entries right and kept that score at every check during follow-up.

<!-- AUTO:VERIFICATION_TIME:START -->
**Why require sustained accuracy?** Across all tasks, 59 of 98 runs that missed the sustained target still finished at or above 99% accuracy. [See the calculations and individual runs](reports/generated/verification.md).
<!-- AUTO:VERIFICATION_TIME:END -->

**What was checked?** The [independent reconstruction](reports/generated/verification.md) checks observed thresholds and held-out examples. The [archived endpoint measurements](reports/generated/endpoints.md) agree with saved final counts for the retained weights. A [selective CPU recheck](reports/reviews/method-fidelity.md) found that changing the distance calculation for [Baek et al.’s Harmonic loss](https://arxiv.org/abs/2502.01628) left both saved models’ final decisions unchanged. The [failed OrthoGrad + SGD baseline (prior methods)](results/stage3/S3-00_base_orthograd_sgd_lr0.1_mom0.9_s101.json) remains a failure. See the [monitoring limits](reports/generated/monitoring.md) and [hypothesis decisions](reports/reviews/record-verification.md#registered-questions).

**Read the curves.** Higher held-out accuracy ↑ is better at the same step. A curve that reaches and holds the target farther left needs fewer updates ↓.

*In the summary, explorer and animation, A and B are our recipes. Jordan et al.’s Muon and Loshchilov and Hutter’s AdamW are prior baselines. Both our recipes qualified on every one-layer seed shown. The displayed AdamW baseline (prior work) qualified on only one.*

![Illustrated summary of the research question, method and results](assets/publication/social.png)

[![Explore accuracy curves, seeds and predictions](assets/publication/explorer.png)](https://burnycoder.github.io/faster-grokking-of-modular-addition-in-toy-transformer/)

![Recorded learning curves on a common step axis](assets/publication/comparison.gif)

## How did our recipes compare by task and seed?

**↓ Lower is better within each task.** Compare steps and seconds to the start of sustained 99% accuracy, then check the fraction of runs that collapsed. A run that never reached 99% cannot register a collapse, so read that column alongside the [non-finishers (DNF)](reports/standardized-methods-review.md#events-windows-and-timing).

<!-- AUTO:TLDR_VERDICT:START -->
The archive contains **269 screening runs** and 101,625 recorded evaluations. Of these runs, **171** met the sustained criterion, **98** did not and **56** fell below 95% after reaching 99% within budget. Numerical failures account for 1 of the non-finishers. A run can recover from a drop in accuracy and later qualify. All 171 early stops have a qualifying window. None of the archived runs used confirmation seeds. The archive supports screening comparisons. It cannot establish a state-of-the-art result.

| Task | Configuration | Steps to target by seed ↓ | Median steps ↓ | Median seconds ↓ | Runs with collapse ↓ |
|---|---|---|---:|---:|---:|
| One layer · addition 30% | **Our recipe A** · GO-MUON + row clipping (prior methods) | 1,200 / 1,440 / 2,200 | 1,440 | 75.90 | 0/3 |
| One layer · addition 30% | **Our recipe B** · AngularMuown (prior optimizer) | 460 / 450 / 400 | 450 | 14.29 | 0/3 |
| One layer · addition 30% | **Prior baseline** · Muon | 1,190 / 1,680 / 910 | 1,190 | 31.99 | 0/3 |
| Two layers · addition 50% | **Our recipe A** · GO-MUON + row clipping (prior methods) | 150 / 680 / 160 | 160 | 24.01 | 0/3 |
| Two layers · addition 50% | **Our recipe B** · AngularMuown (prior optimizer) | 260 / 250 / 280 | 260 | 11.56 | 0/3 |
| Two layers · addition 50% | **Prior baseline** · Muon | 600 / 800 / 650 | 650 | 24.17 | 0/3 |
| Two layers · addition 30% | **Our recipe A** · GO-MUON + row clipping (prior methods) | 5,150 / 4,100 | 4,625.0 | 393.49 | 1/2 |
| Two layers · addition 30% | **Our recipe B** · AngularMuown (prior optimizer) | 1,520 / 1,130 | 1,325.0 | 56.87 | 0/2 |
| Two layers · addition 30% | **Prior baseline** · Muon | 4,950 / DNF | unresolved | unresolved | 0/2 |
| Division | **Our recipe A** · GO-MUON + row clipping (prior methods) | 170 / 1,650 / 190 | 190 | 16.82 | 0/3 |
| Division | **Our recipe B** · AngularMuown (prior optimizer) | 370 / 380 / 380 | 380 | 16.86 | 0/3 |
| Division | **Prior baseline** · Muon | 600 / 900 / 760 | 760 | 26.81 | 0/3 |
| Permutation composition | **Our recipe A** · GO-MUON + row clipping (prior methods) | 340 / 1,270 / 400 | 400 | 36.48 | 0/3 |
| Permutation composition | **Our recipe B** · AngularMuown (prior optimizer) | 580 / 430 / 550 | 550 | 25.84 | 0/3 |
| Permutation composition | **Prior baseline** · Muon | 2,250 / 2,400 / 2,200 | 2,250 | 80.06 | 0/3 |
<!-- AUTO:TLDR_VERDICT:END -->

Each row uses the same seed order (101, 102, 103). The 30% two-layer addition comparison has only the first two matched seeds. This table withholds medians if any selected seed did not finish. The stage figures and paper also show a median step when a strict majority qualified, ranking non-finishers last. DNF means the run never qualified by its search deadline. A collapse means accuracy fell below 95% after first reaching 99%. The seconds measure time to the qualifying start and exclude the later verification period.

**How much can we infer?** Even three wins out of three pairs leave large uncertainty. See the [paired differences, exact intervals and run links](reports/generated/paired.md), [all settings including failures](reports/generated/configurations.md) and [repeated-seed counterexample](reports/generated/archive.md). We also tested prior baselines ([Vyas et al.’s SOAP](https://arxiv.org/abs/2409.11321), [Chen et al.’s Lion](https://arxiv.org/abs/2302.06675) and [Loshchilov and Hutter’s AdamW](https://arxiv.org/abs/1711.05101)), alternative losses, our random-label control and changes to initialization. Our [adaptations of prior EGD and clipping methods](reports/reviews/technical-audit.md#implementation-differences-in-the-controls) differ from the upstream comparison scripts.

- **Where our recipe A struggled.** On two layers with 30% of the table, our recipe A dropped below 95% after reaching 99% on one seed. It later qualified. The prior Muon baseline missed the sustained target on one seed.
- **Other tasks.** Both our recipes used fewer median updates than the prior Muon baseline on [division](reports/generated/stage4_moddiv_table.md) and [permutation composition](reports/generated/stage4_s5_table.md). Our recipe A varied substantially across seeds. The registered comparison with a tuned AdamW baseline (prior work) is pending. Division is order-sensitive even though multiplication modulo a prime is commutative.
- **A reversal under different initialization.** With [our three-matrix scaling and normalized readout](reports/generated/stage4_track2_table.md), the prior Muon baseline qualified on every one-layer seed. Our recipe B with weight decay failed on every seed. [Hampton et al.](https://arxiv.org/abs/2611.03156) scaled two embedding tables. We also scaled the readout.

## Architecture and experimental pipeline

*Our transformer variants and training pipeline use prior optimizers. The labels A and B refer to our recipes.*

![Network architecture and optimizer interventions](assets/publication/architecture.png)

![Experimental setup, comparisons and evidence](assets/publication/experiment.png)

```mermaid
flowchart LR
    Data["Our GPU datasets based on Nanda et al. and Power et al.\nAddition p=113 at 30% and p=97 at 50% or 30%\nOur controls include division, permutations and random labels"]
    Model["Our transformer variants\nNanda-style 1L ReLU without LayerNorm\nPower-style 2L pre-LayerNorm GELU"]
    Loss["Prior losses · log1p-CE, stock fp32 CE, StableMax, Harmonic\nOur adaptation of Tao et al.’s R2G penalty"]
    OptA["Our recipe A · prior components\nChe’s GO-MUON + Amsel et al.’s Polar Express\nVolchkov and Rivlin’s row clipping + prior log1p-CE"]
    OptB["Our recipe B · prior components\nHübler et al.’s AngularMuown + Amsel et al.’s Polar Express\nPrior log1p-CE, no clipping in the selected setting"]
    Baselines["Prior baselines with our settings\nAdamW, Lion + clipping, GO-MUON without clipping (SVD),\nMuon, our Lean5 variant, SOAP, OrthoGrad, Grokfast-EMA, EGD-RSVD"]
    Eval["Our evaluator\nHeld-out accuracy ↑ · Steps, seconds and estimated FLOPs to target ↓\nCollapse and non-completion rates ↓"]
    Mech["Our exploratory diagnostics based on prior Fourier analysis\n(k,k) power share, K_95, restricted loss at K in {5,10,20},\nfloat64 probes, RMS and spectral norms, N_eff, cos(G,W)"]
    Out["Outputs and publication targets\n(results/ -> Tables, Figures, Paper PDF,\nLive Dashboard, GitHub Pages UI, HF Collection)"]

    Data --> Model --> Loss
    Loss --> OptA --> Eval
    Loss --> OptB --> Eval
    Loss --> Baselines --> Eval
    Eval --> Mech --> Out
```

---


## Research question and prior work

Can an optimizer shorten the wait for generalization without increasing later failures? [Power et al.](https://arxiv.org/abs/2201.02177) documented delayed generalization. [Nanda et al.](https://arxiv.org/abs/2301.05217) described Fourier circuits in a modular-addition model. We compare training recipes within the same local setup. The screening results cannot establish a cross-paper speed record.

| Method from prior work | What it changes | Role in our study |
|---|---|---|
| [Jordan et al.’s Muon](https://github.com/KellerJordan/Muon) and [Wang’s Lean5](https://arxiv.org/abs/2607.20512) | Change the singular values or scale of matrix updates | Selected prior baseline and our unit-scale variant, respectively |
| [Che’s GO-MUON](https://arxiv.org/abs/2608.09763) | Weights matrix updates by curvature | Our recipe A and separate unclipped baselines |
| [Hübler et al.’s AngularMuown](https://arxiv.org/abs/2606.23637) | Learns row directions and lengths separately | Our recipe B |
| [Amsel et al.’s Polar Express](https://arxiv.org/abs/2505.16932) | Approximates the polar factor with polynomials | Five steps (PE5) in both our recipes and the selected prior baseline |
| [Volchkov and Rivlin’s Clip to Grok](https://github.com/NiftyliuS/cliptogrok) | Limits the length of each weight row (RowClip) | Our recipe A and clipped versions of prior baselines |
| [Barron et al.’s accurate cross-entropy](https://arxiv.org/abs/2610.31642) and [Janati et al.’s precision study](https://arxiv.org/abs/2608.07436) | Reduce or study rounding error at high confidence | Our implementation of prior `log1p`-CE and precision controls |
| [Liang et al.’s cautious optimizers](https://arxiv.org/abs/2411.16085), including [their C-Muon](https://arxiv.org/pdf/2411.16085#page=24) | Mask update components that disagree with the gradient | Our variant rescales the mask and leaves decay unscaled. We considered it for our recipe B. |
| [Lee et al.’s Grokfast-EMA](https://arxiv.org/abs/2405.20233) and [Prieto et al.’s OrthoGrad (⊥Grad)](https://arxiv.org/abs/2501.04697) | Amplify persistent gradients or remove the radial gradient component | Prior baselines alongside our global gradient normalization control |
| [Saheb Pasand and Dohmatob’s EGD](https://arxiv.org/abs/2510.04930) and [Vyas et al.’s SOAP](https://arxiv.org/abs/2409.11321) | Modify singular values or precondition gradients in a learned basis | Our randomized SVD adaptation of the former and a prior baseline for the latter |
| [Prieto et al.’s StableMax](https://arxiv.org/abs/2501.04697), [Baek et al.’s Harmonic loss](https://arxiv.org/abs/2502.01628) and [Tao et al.’s R2G](https://arxiv.org/abs/2612.26251) | Change the output probabilities or penalize internal representations | Our separate loss controls and [input-only adaptation of the prior penalty](reports/reviews/method-fidelity.md#other-corrections-and-limits) |

The [literature review](reports/literature-review.md), [method comparison](reports/state-of-the-art-review.md) and [evaluation guide](reports/standardized-methods-review.md) cover the reference implementations, adaptations and differences in training budgets. The [full run table](reports/generated/all_runs_table.md) includes losses, negative results and controls by run.

## How to read the experiment

**In everyday terms**, we ask the network to fill in missing entries of the clock table. Getting nearly all the answers right once may be temporary. We continue checking to see how long the score holds. Even an algorithm that learns in fewer updates can take longer if each update is expensive.

**In technical terms**, the one-layer network uses ReLU without LayerNorm and trains on the entire training split per update. The local two-layer network uses pre-LayerNorm, GELU and minibatches. The held-out entries come from a random split of ordered pairs. Sometimes the reverse pair is in training. Repeated evaluation and model selection make these development splits. See the [split builder](src/fastgrok/data.py) and [registered protocol](reports/preregistration.md).

The recorded screening event requires at least 99% held-out accuracy at every **sampled** evaluation across the specified follow-up. Brief dips between checks are possible. The recorded early stops differ from the planned full budget. The registered longer follow-up, causal ablations, paired confirmation and dedicated timing tests remain pending.

**What needs retraining?** Our standard two-layer model computes attention on normalized inputs and adds its output to the original residual stream. [Power et al.’s code](https://github.com/openai/grok/blob/3d64b1d8c1d595dd8ebdb7771998823f1b14c7b3/grok/transformer.py#L201-L236) normalizes after addition. [Lee et al.’s Grokfast implementation](https://github.com/ironjr/grokfast/blob/93b2248e351d4bb9e4dda8ac32a6999b8970404b/main.py#L35-L40) adds attention to the normalized input. A separate experiment also scaled the readout. Historical minibatch runs lacked the requested training-accuracy trigger. The saved curves describe our local versions. A direct replication needs [new matched runs under one monitoring policy](reports/reviews/record-verification.md#handoff-for-retraining).

### Mathematical formulation

For each 2D hidden matrix $`W \in \mathbb{R}^{m \times n}`$, **our recipe A** approximates the matched curvature-weighted spectral oracle in [Che’s GO-MUON, Eqs. 17–35](https://arxiv.org/abs/2608.09763) with lazy $K=4$ trace-normalized OAS-shrunk Kronecker factors $`P_A = \mathrm{OAS}(\widehat{A}_t)^{-1/4}`$ (sample-and-hold, no EMA) and $`P_B = \bar{B}_t^{-1/4}`$ (backward EMA $`\beta_B = 0.97`$). The polynomial in the update is [Amsel et al.’s Polar Express](https://arxiv.org/abs/2505.16932).

```math
C_t = P_B \widehat{M}_t P_A, \qquad D_{0,t} = P_B \,\operatorname{PolarExpress}_{5}(C_t)\, P_A
```

```math
D_t = \sqrt{\max\!\left(1, \frac{m}{n}\right)} \cdot \frac{\sqrt{\min(m, n)}}{\Vert D_{0,t}\Vert _F} D_{0,t}
```

This formula describes nonzero directions away from the implementation's norm floor. Here OAS denotes shrinkage after dividing a nondegenerate Gram matrix by its mean diagonal. The local calculation floors eigenvalues before taking inverse fourth roots. Normalizing before smoothing changes the relative weight of past gradients compared with [Che, Eqs. 17–22](https://arxiv.org/pdf/2608.09763#page=5). The [optimizer](src/fastgrok/optimizers.py) forms Gram products in float32, uses float64 for shrinkage and the eigensolve, applies the backward moving average with coefficient $`\beta_B^K`$ at refreshes, and guards the zero direction.

**Our recipe A** replaces the SVD-based polar factor with five steps of [Amsel et al.’s Polar Express](https://arxiv.org/abs/2505.16932). It then applies [Volchkov and Rivlin’s per-row $\ell_2$ projection](https://github.com/NiftyliuS/cliptogrok) $`\mathbf{w}_i \leftarrow \mathbf{w}_i \min(1, c/\Vert \mathbf{w}_i\Vert _2)`$ after each update. We set `init_norm=None` in Track 1A to preserve the same initialization within a seed.

**Both our recipes** use [our implementation](src/fastgrok/losses.py) of the prior cancellation-resistant cross-entropy $`\mathcal{L} = \operatorname{softplus}(\operatorname{logsumexp}_{j \neq y}(z_j - z_y))`$ ([Barron et al.](https://arxiv.org/abs/2610.31642), [Janati et al.](https://arxiv.org/abs/2608.07436)). In exact arithmetic $`\mathbf{1}^\top \nabla_z \mathcal{L} = 0`$. Floating-point rounding can change that sum.

**Our recipe B** came from a screen of curvature-free matrix optimizers. We tested [Jordan et al.’s Muon](https://github.com/KellerJordan/Muon), [NVIDIA’s AdaptiveMuon](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/6cad656faf9db8c559eff47abfedd012e673f52d/emerging_optimizers/orthogonalized_optimizers/adaptive_muon.py) (our runs named for [Li et al.’s NorMuon](https://arxiv.org/abs/2510.05491)), [NVIDIA’s MuonHyperball](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/6cad656faf9db8c559eff47abfedd012e673f52d/emerging_optimizers/orthogonalized_optimizers/muon_hyperball.py), [Hübler et al.’s AngularMuown](https://arxiv.org/abs/2606.23637) and our variant of [Liang et al.’s C-Muon](https://arxiv.org/pdf/2411.16085#page=24). We selected the [unclipped combination](reports/generated/stage3_3seed_table.md) of Hübler et al.’s optimizer with the prior PE5 and `log1p`-CE methods.

---

## Glossary of Key Terms (Layman + Expert)

| Term | Layman Explanation | Expert Definition |
| :--- | :--- | :--- |
| **Grokking** | Suddenly generalizing to unseen test problems long after memorizing the training set. | Delayed improvement on held-out examples after strong fitting of the training set ([Power et al., 2022](https://arxiv.org/abs/2201.02177)). |
| **Steps to sustained accuracy ↓ ($`T_{\text{sustained}}^{99}`$)** | Higher accuracy is better. The sooner the model reaches and holds the target, the better. | Earliest step $`t \le \text{search\_budget}`$ with held-out accuracy $`\ge 99\%`$ that stays $`\ge 99\%`$ at every evaluation across $`[t, t + H_{\min}]`$ ($`H_{\min} = 10{,}000`$ confirmatory, see [registration §4](reports/preregistration.md#4-exact-metrics-evaluation-cadence--stability-protocol)). |
| **Softmax collapse** (Prieto et al.) | Rounding at high confidence can erase small contributions to the softmax denominator. | Floating-point absorption in `float32` $`\log\sum_j e^{z_j}`$ can alter tiny gradients. The numerical effect and a later accuracy drop are different observations ([Prieto et al., 2025](https://arxiv.org/abs/2501.04697), [Janati et al., 2026](https://arxiv.org/abs/2608.07436)). |
| **Polar orthogonalization** in Jordan et al.’s Muon and Amsel et al.’s Polar Express | Balancing the matrix update by changing its singular values. | Replacing momentum matrix $`M = U\Sigma V^\top`$ with an approximation of its polar factor $`UV^\top`$ via GPU matmul minimax polynomials ([Amsel et al., 2025](https://arxiv.org/abs/2505.16932)). |
| **Che’s GO-MUON** (prior work) | A curvature-aware version of Jordan et al.’s Muon that scales input/output geometry before balancing directions. | Matched spectral oracle $`D_0 = P_B \operatorname{Polar}(P_B \widehat{M} P_A) P_A`$ using lazy $K=4$ OAS-shrunk Kronecker K-FAC inverse fourth roots and Frobenius grafting ([Che, 2026](https://arxiv.org/abs/2608.09763)). |
| **Our adaptation of Hübler et al.’s AngularMuown** | Separates learning each neuron’s direction from learning its scale. | [The prior method](https://arxiv.org/abs/2606.23637) uses $`W = \operatorname{Diag}(g)U`$. Our recipe B projects gradients onto row tangent spaces before momentum and Amsel et al.’s Polar Express, schedules the direction update with $`\kappa_t = (1+c(t-t_w)_+)^{-p}`$ and renormalizes the rows. It updates $g$ at a fixed auxiliary rate using [Kingma and Ba’s Adam](https://arxiv.org/abs/1412.6980) with decoupled decay. |
| **Volchkov and Rivlin’s per-row $`\ell_2`$ clipping** (prior work) | Capping each neuron's weight length every step to constrain weight magnitudes. | Post-step Euclidean ball projection $`\mathbf{w}_{\text{row}} \leftarrow \mathbf{w}_{\text{row}}\min(1, c/\Vert \mathbf{w}_{\text{row}}\Vert _2)`$ for the selected rows, optionally with weight decay ([Volchkov & Rivlin, 2026](https://github.com/NiftyliuS/cliptogrok)). |
| **Prieto et al.’s naïve loss minimization and $`\perp`$Grad** | Increasing weight lengths can raise confidence without learning better rules. The authors’ method removes the radial component. | [Prieto et al.](https://arxiv.org/abs/2501.04697) subtract the gradient component $`\frac{\langle g,w\rangle}{\Vert w\Vert ^2}w`$ parallel to $w$. |
| **Our Fourier diagnostics** · 2D DFT `(k,k)` power share and `K_95` | Measuring how much of the variation in model scores follows waves that depend only on the sum modulo the table size. | Fraction of non-DC 2D Fourier logit power on the task-aligned `(k,k)` diagonal plus exploratory `K_95` (historical search can miss earlier successes, see the [endpoint check](reports/generated/endpoints.md)) and prefix restricted/excluded loss at `K ∈ {5, 10, 20}` ([Nanda et al., 2023](https://arxiv.org/abs/2301.05217), [Janati et al., 2026](https://arxiv.org/abs/2608.07436)). |

---

## Results & Visualizations (Auto-Generated from `results/`)

**Transfer tests.** Farther left means fewer steps ↓. In panel B, lower also means fewer seconds ↓. A cross at the deadline marks a run that missed the target. Compare our recipes A and B, both based on prior optimizers, within the same task and initialization.

![Cross-task performance, timing and initialization variants](assets/stage4_generalization_controls.png)

**One-layer selection.** Shorter bars in panel A mean fewer steps ↓. The [Fourier diagnostics](reports/standardized-methods-review.md#mechanism-and-inference) in panels B and C have no preferred direction. Our recipe B uses Hübler et al.’s AngularMuown. Our variant of Liang et al.’s C-Muon was another option. Our recipe A uses Che’s GO-MUON with clipping. The other optimizers are prior baselines.

![Three-seed screening and descriptive Fourier diagnostics](assets/stage3_selection_gate.png)

**Single-seed comparisons.** Higher accuracy ↑ is better in panel A. In panel B, the lower left means fewer steps ↓ and fewer seconds ↓. Panel C describes Fourier patterns. Our recipe A uses clipping. Unclipped variants of Che’s GO-MUON and the other reference optimizers are prior baselines. We varied loss precision and included a random-label control.

![Stage 2 Baselines & Controls Comparison](assets/stage2_baselines_comparison.png)

**Pilot.** Higher accuracy ↑ and lower cross-entropy loss ↓ are better. In panel C, compare accuracy at the same number of retained modes. Fourier power share has no preferred direction. Our first recipe A setting reached 99% but missed the sustained target.

![Stage 1 Pilot Diagnostics](assets/stage1_pilot_diagnostics.png)

### Stage 4 screening on our two-layer model $p=97$ (`50% BS=512`, Track 1A `init_norm=None`)

**Our recipe A used the fewest median updates. Our recipe B took the least training time to reach the target.** This compares the selected settings with the prior Muon baseline in the [matched results](reports/generated/verification.md). The [full table](reports/generated/stage4_power50_table.md) also includes settings tested on one seed.

In the tables below, **prior components** include Amsel et al.’s PE5 (also labeled PolarExp-5), Volchkov and Rivlin’s RowClip and the prior `log1p`-CE loss. We chose the [settings and combinations](#research-question-and-prior-work). Our candidate pool includes alternatives that we did not select.

<!-- AUTO:STAGE4_PROGRESS:START -->
The addition comparison below uses the local pre-LayerNorm model. The same held-out pairs guided selection and evaluation. The shorter follow-up and absence of independent confirmation limit all comparisons.
<!-- AUTO:STAGE4_PROGRESS:END -->

**↓ Lower is better.** Sustained steps and seconds measure how soon the qualifying interval began. The restricted mean counts each non-finisher at the search deadline. Compare DNF and collapse counts only across equal numbers of seeds. The budget and follow-up window describe the experiment.

<!-- AUTO:STAGE4_POWER50_TABLE:START -->
| Task · train share · track | Setting | Seeds | Sustained steps ↓ | Budget + window | Restricted mean ↓ | Median seconds¹ ↓ | DNF ↓ | Runs with collapse ↓ |
|---|---|---|---|---:|---:|---:|---:|---:|
| mod_add_power · 50% · 1A | **Prior baseline** · Loshchilov and Hutter · AdamW (lr=1e-3, wd=1.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Loshchilov and Hutter · AdamW (lr=3e-3, wd=1.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Loshchilov and Hutter · AdamW (lr=3e-3, wd=2.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Loshchilov and Hutter · AdamW (lr=3e-3, wd=3.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Loshchilov and Hutter · AdamW + RowClip (c=1.75, lr=1e-3, wd=1.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Loshchilov and Hutter · AdamW + RowClip (c=1.75, lr=3e-3, wd=1.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Loshchilov and Hutter · AdamW + RowClip (c=1.75, lr=3e-3, wd=2.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Che · Go-MUON (PE5, K=4, lr=0.02, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Che · Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 1,770 / DNF / 160 | 6,000 + 5,000 | 2,643.3 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Lee et al. · Grokfast-EMA (a=0.98, l=2.0) + AdamW (lr=1e-3, wd=1.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Chen et al. · Lion (no-clip, lr=3e-4, wd=1.0) + log1p-CE | 101 | 3,650 | 6,000 + 5,000 | 3,650.0 | 70.59 | 0 | 0 |
| mod_add_power · 50% · 1A | **Prior baseline** · Chen et al. · Lion + RowClip (c=1.75, lr=1e-3, wd=0.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | **Prior baseline** · Chen et al. · Lion + RowClip (c=1.75, lr=1e-3, wd=0.1, init=None) + log1p-CE | 101 / 102 / 103 | 3,500 / DNF / 3,250 | 6,000 + 5,000 | 4,250.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | **Prior baseline** · Chen et al. · Lion + RowClip (c=2.0, lr=1e-3, wd=0.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | **Prior baseline** · Jordan et al. · Muon (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 600 / 800 / 650 | 6,000 + 5,000 | 683.3 | 24.17 | 0 | 0 |
| mod_add_power · 50% · 1A | **Prior baseline** · Jordan et al. · Muon (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | 101 | 1,630 | 6,000 + 5,000 | 1,630.0 | 67.64 | 0 | 0 |
| mod_add_power · 50% · 1A | **Prior baseline** · Jordan et al. · Muon (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | 1,430 | 6,000 + 5,000 | 1,430.0 | 55.74 | 0 | 0 |
| mod_add_power · 50% · 1A | **Prior baseline** · Jordan et al. · Muon (PE5, lr=0.10, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | **Prior baseline** · Prieto et al. · OrthoGrad + AdamW (lr=3e-3, wd=0) + log1p-CE | 101 | 3,300 | 6,000 + 5,000 | 3,300.0 | 101.86 | 0 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Vyas et al. · SOAP (lr=1e-3, wd=1.0, aux_wd=1.0) + log1p-CE | 101 | 5,350 | 6,000 + 5,000 | 5,350.0 | 580.85 | 0 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Vyas et al. · SOAP (lr=3e-3, wd=1.0, aux_wd=1.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Vyas et al. · SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Our recipe** · Che’s optimizer + prior methods · CandA: Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | 101 / 102 / 103 | 150 / 680 / 160 | 6,000 + 5,000 | 330.0 | 24.01 | 0 | 0 |
| mod_add_power · 50% · 1A | **Our recipe** · Hübler et al.’s optimizer + prior methods · CandB: AngularMuown (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 | 1,380 | 6,000 + 5,000 | 1,380.0 | 64.56 | 0 | 0 |
| mod_add_power · 50% · 1A | **Our recipe** · Hübler et al.’s optimizer + prior methods · CandB: AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 260 / 250 / 280 | 6,000 + 5,000 | 263.3 | 11.56 | 0 | 0 |
| mod_add_power · 50% · 1A | **Our recipe** · Hübler et al.’s optimizer + prior methods · CandB: AngularMuown (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | 101 | 270 | 6,000 + 5,000 | 270.0 | 14.91 | 0 | 0 |
| mod_add_power · 50% · 1A | **Our recipe** · Hübler et al.’s optimizer + prior methods · CandB: AngularMuown (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 270 / 250 / 290 | 6,000 + 5,000 | 270.0 | 12.80 | 0 | 0 |
| mod_add_power · 50% · 1A | **Our recipe** · Hübler et al.’s optimizer + prior methods · CandB: AngularMuown (PE5, lr=0.10, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | 310 | 6,000 + 5,000 | 310.0 | 15.61 | 0 | 0 |
| mod_add_power · 50% · 1A | **Our recipe** · Hübler et al.’s optimizer + prior methods · CandB: AngularMuown (PE5, lr=0.10, wd=0.50, aux=4e-3, Nanda transfer) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Our variant** · Liang et al.’s optimizer + prior methods · Candidate B alternative: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 | 1,700 | 6,000 + 5,000 | 1,700.0 | 78.04 | 0 | 0 |
| mod_add_power · 50% · 1A | **Our variant** · Liang et al.’s optimizer + prior methods · Candidate B alternative: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.03, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 890 / 1,030 / 1,480 | 6,000 + 5,000 | 1,133.3 | 42.20 | 0 | 0 |
| mod_add_power · 50% · 1A | **Our variant** · Liang et al.’s optimizer + prior methods · Candidate B alternative: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | 101 | 2,750 | 6,000 + 5,000 | 2,750.0 | 114.40 | 0 | 0 |
| mod_add_power · 50% · 1A | **Our variant** · Liang et al.’s optimizer + prior methods · Candidate B alternative: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | 2,000 | 6,000 + 5,000 | 2,000.0 | 90.89 | 0 | 0 |
| mod_add_power · 50% · 1A | **Prior baseline** · Loshchilov and Hutter · AdamW (lr=1e-3, wd=0.1) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | **Prior baseline** · Loshchilov and Hutter · AdamW (lr=1e-3, wd=0.3) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Loshchilov and Hutter · AdamW (lr=1e-3, wd=0.5) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | **Prior baseline** · Loshchilov and Hutter · AdamW (lr=3e-4, wd=0.5) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | **Prior baseline** · Jordan et al. · Muon (PE5, lr=0.02, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 | 630 | 6,000 + 5,000 | 630.0 | 22.70 | 0 | 0 |
| mod_add_power · 50% · 1A | **Prior baseline** · Jordan et al. · Muon (PE5, lr=0.03, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | 1,440 | 6,000 + 5,000 | 1,440.0 | 57.32 | 0 | 0 |

¹ Seconds to the qualifying start are summarized only for groups in which every run qualified. DNF means no recorded sustained crossing within budget. Restricted means count such runs at the search deadline. Repeated settings on one seed do not give independent samples.
<!-- AUTO:STAGE4_POWER50_TABLE:END -->

### Stage 3 selection (Auto-Generated from `results/`)

<!-- AUTO:STAGE3_SUMMARY:START -->
The table below shows selected screening groups. The ranking is exploratory. Some groups pool settings across stages. For all configurations, including those without a full seed triplet, see the configuration table.
<!-- AUTO:STAGE3_SUMMARY:END -->

### Selected screening triplets on one-layer addition

**Our recipe B used fewer median updates than the selected Muon and SOAP baselines (prior work). Our recipe A needed more than either.** The origin column distinguishes our recipes, variants and controls from prior baselines. The [local configurations](reports/generated/configurations.md) give the hyperparameters and individual runs.

**↓ Lower is better.** Rank 1 is best. The last column describes Fourier patterns and has no preferred direction.

<!-- AUTO:STAGE3_3SEED_TABLE:START -->
| Rank ↓ | Origin | Method (prior `log1p`-CE unless noted) · our Nanda-style 1L `p=113` 30%, `10k+5k` | Steps by seed ↓ | Median steps ↓ | Mean steps ↓ | Median seconds ↓ | Seeds with collapse ↓ | Median `N_eff` / `cfam` (diagnostics) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Our recipe** · Hübler et al.’s optimizer + prior methods | Selected B: AngularMuown (PE5, lr=0.10, wd=0.50, no-clip) | `460 / 450 / 400` | **450** | 436.7 | **14.29 s** | `0/3` | `2.6` / `98.9%` |
| 2 | **Our recipe** · Hübler et al.’s optimizer + prior methods | CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.35, no-clip) | `470 / 630 / 480` | **480** | 526.7 | **14.83 s** | `0/3` | `1.9` / `99.0%` |
| 3 | **Our variant** · Liang et al.’s optimizer + prior methods | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50, no-clip) | `600 / 1,050 / 580` | **600** | 743.3 | **18.07 s** | `0/3` | `6.7` / `88.3%` |
| 4 | **Our recipe** · Hübler et al.’s optimizer + prior methods | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.50, no-clip) | `650 / 990 / 480` | **650** | 706.7 | **19.46 s** | `0/3` | `3.0` / `99.2%` |
| 5 | **Our recipe** · Hübler et al.’s optimizer + prior methods | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, no-clip) | `1,200 / 810 / 800` | **810** | 936.7 | **24.07 s** | `0/3` | `1.9` / `99.0%` |
| 6 | **Our variant** · Liang et al.’s optimizer + prior methods | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, no-clip) | `810 / 790 / 1,480` | **810** | 1,026.7 | **24.49 s** | `0/3` | `7.8` / `96.0%` |
| 7 | **Our variant** · Liang et al.’s optimizer + prior methods | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25) + RowClip c=4 | `880 / 920 / 990` | **920** | 930.0 | **26.38 s** | `0/3` | `6.2` / `96.0%` |
| 8 | **Our variant** · Liang et al.’s optimizer + prior methods | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50) + RowClip c=4 | `1,030 / 650 / 1,180` | **1,030** | 953.3 | **30.58 s** | `0/3` | `7.2` / `83.8%` |
| 9 | **Prior baseline** · Jordan et al. | Selected baseline: Muon (PE5, lr=0.10, wd=0.50, no-clip) | `1,190 / 1,680 / 910` | **1,190** | 1,260.0 | **31.99 s** | `0/3` | `55.9` / `40.2%` |
| 10 | **Prior baseline** · Vyas et al. | Baseline: SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) | `1,200 / 1,070 / 1,230` | **1,200** | 1,166.7 | **65.88 s** | `0/3` | `5.0` / `84.9%` |
| 11 | **Prior baseline** · Jordan et al. | Baseline: Muon (PE5, lr=0.06, wd=0.50, no-clip) | `1,440 / 1,890 / 1,200` | **1,440** | 1,510.0 | **38.17 s** | `0/3` | `55.8` / `39.6%` |
| 12 | **Our recipe** · Che’s optimizer + prior methods | Selected A: Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip c=4 | `1,200 / 1,440 / 2,200` | **1,440** | 1,613.3 | **75.90 s** | `0/3` | `55.1` / `52.0%` |
| 13 | **Prior baseline** · Jordan et al. | Baseline: Muon (PE5, lr=0.06, wd=0.25, no-clip) | `1,440 / 2,100 / 1,370` | **1,440** | 1,636.7 | **35.55 s** | `0/3` | `55.9` / `58.2%` |
| 14 | **Our recipe** · Che’s optimizer + prior methods | CandA Alt: Go-MUON (PE5, K=4, lr=0.04, wd=0.20, no-clip) | `1,030 / 1,520 / 1,590` | **1,520** | 1,380.0 | **76.84 s** | `0/3` | `54.8` / `55.0%` |
| 15 | **Our control** · prior optimizer by Jordan et al. | Precision control: Muon (PE5, lr=0.04, wd=0.2) + CE on float64-cast logits | `2,050 / 2,600 / 2,200` | **2,200** | 2,283.3 | **58.69 s** | `0/3` | `47.0` / `—` |
| 16 | **Our control** · prior optimizer by Jordan et al. | Precision control: Muon (PE5, lr=0.04, wd=0.2) + log1p-CE | `2,200 / 3,050 / 2,150` | **2,200** | 2,466.7 | **62.22 s** | `0/3` | `48.3` / `—` |
| 17 | **Prior baseline** · Loshchilov and Hutter | Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0) | `3,900 / 2,800 / 2,350` | **2,800** | 3,016.7 | **36.03 s** | `0/3` | `2.1` / `99.9%` |
| 18 | **Prior baseline** · Loshchilov and Hutter | Baseline: AdamW (lr=3e-3, wd=2.0) | `9,650 / 2,850 / DNF` | **9,650** | unresolved | **unresolved** | `2/3` | `2.2` / `99.7%` |
| 19 | **Prior baseline** · Loshchilov and Hutter | Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0) | `2,450 / DNF / DNF` | **DNF** | unresolved | **unresolved** | `2/3` | `1.4` / `—` |
| 20 | **Prior baseline** · Loshchilov and Hutter | Baseline: AdamW (lr=3e-3, wd=3.0) | `3,100 / DNF / DNF` | **DNF** | unresolved | **unresolved** | `2/3` | `1.6` / `—` |

Fewer steps (`T_s99`) and seconds (`W_s99`) to sustained 99% accuracy are better. Steps are shown for seeds 101 / 102 / 103. We rank by median steps, then seeds with a collapse, mean steps and median seconds. DNF means no qualifying interval within budget. Non-finishers rank at budget + 1. The mean step and median time require all three observations.

**No preferred direction.** `N_eff` is the effective number of Fourier modes based on uncentered power. `cfam` measures the class-centered share of power in the addition family. A dash means at least one seed lacks that measurement.
<!-- AUTO:STAGE3_3SEED_TABLE:END -->

*Full auto-generated table of all official Stage 1–4 runs is archived in [`reports/generated/all_runs_table.md`](reports/generated/all_runs_table.md) and [`reports/experiments/experiments.md`](reports/experiments/experiments.md).*

### Held-out predictions compared with the correct answers

**An exact match is best.** These are final predictions for the same inputs. `OK` means the predicted number equals the target. `MISS` means it differs. A larger answer has no advantage. A higher probability in parentheses means greater confidence, even when the answer is wrong. Our random-label control has its own targets. The other columns use the addition rule.

<!-- AUTO:STAGE1_SAMPLES:START -->
| Operands | Addition target | **Our recipe B** · AngularMuown (prior optimizer) | **Our recipe A** · GO-MUON + row clipping (prior methods) | Prior baseline · SOAP | Our control · random-label prediction vs its target |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `41 + 81 (mod 113)` | `9` | `9` (`>0.999`, OK) | `9` (`>0.999`, OK) | `9` (`>0.999`, OK) | `67` vs `32` (`0.845`, MISS) |
| `16 + 33 (mod 113)` | `49` | `49` (`>0.999`, OK) | `49` (`>0.999`, OK) | `49` (`0.999`, OK) | `95` vs `78` (`0.563`, MISS) |
| `94 + 13 (mod 113)` | `107` | `107` (`>0.999`, OK) | `107` (`0.994`, OK) | `107` (`>0.999`, OK) | `1` vs `107` (`0.808`, MISS) |
| `39 + 21 (mod 113)` | `60` | `60` (`>0.999`, OK) | `60` (`0.773`, OK) | `60` (`0.998`, OK) | `62` vs `30` (`0.414`, MISS) |
| `45 + 18 (mod 113)` | `63` | `63` (`>0.999`, OK) | `63` (`>0.999`, OK) | `63` (`>0.999`, OK) | `91` vs `70` (`0.902`, MISS) |
<!-- AUTO:STAGE1_SAMPLES:END -->

### Published checkpoints

**↓ Fewer steps to sustained accuracy are better** within the same task and budget. DNF means the run missed the target. The saved update records when we saved the weights and has no preferred direction. Each link represents one seed. The origin column credits the method. We trained all the checkpoints here, including the prior baselines. All comparison settings come from the [local search](reports/generated/configurations.md).

<!-- AUTO:PUBLIC_MODELS:START -->
| Origin | Checkpoint and settings | Seed | Steps to sustained accuracy ↓ | Saved update |
|---|---|---:|---:|---:|
| **Our recipe** · Che’s optimizer + prior methods | [Local two-layer model 30% BS=512: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candA-go-muon-pe5-clip175-power2l-p97-30pct) | 101 | 5,150 | 10,150 |
| **Our recipe** · Hübler et al.’s optimizer + prior methods | [Local two-layer model 30% BS=512: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candB-angmuown-pe5-power2l-p97-30pct) | 101 | 1,520 | 6,520 |
| **Our recipe** · Hübler et al.’s optimizer + prior methods | [S5: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candB-angmuown-pe5-s5) | 101 | 580 | 5,580 |
| **Our recipe** · Che’s optimizer + prior methods | [S5: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candA-go-muon-pe5-clip175-s5) | 101 | 340 | 5,340 |
| **Our recipe** · Hübler et al.’s optimizer + prior methods | [Mod-Div p=97: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candB-angmuown-pe5-moddiv-p97) | 101 | 370 | 5,370 |
| **Our recipe** · Che’s optimizer + prior methods | [Mod-Div p=97: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candA-go-muon-pe5-clip175-moddiv-p97) | 101 | 170 | 5,170 |
| **Prior baseline** · Jordan et al. | [Muon (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-base-muon-pe5-power2l-p97) | 102 | 800 | 5,800 |
| **Our recipe** · Che’s optimizer + prior methods | [CandA: Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candA-go-muon-pe5-clip175-power2l-p97) | 102 | 680 | 5,680 |
| **Our recipe** · Hübler et al.’s optimizer + prior methods | [CandB: AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3, no-clip) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candB-angmuown-pe5-power2l-p97) | 102 | 250 | 5,250 |
| **Our recipe** · Hübler et al.’s optimizer + prior methods | [CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.50, c_ang=2e-3) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-angmuown-pe5-lr010-wd05-nanda1l-p113) | 101 | 460 | 5,460 |
| **Prior baseline** · Vyas et al. | [SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s3-base-soap-wd3-nanda1l-p113) | 101 | 1,200 | 6,200 |
| **Our variant** · Liang et al.’s optimizer + prior methods | [CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-cmuon-pe5-wd05-noclip-nanda1l-p113) | 101 | 600 | 5,600 |
| **Our recipe** · Che’s optimizer + prior methods | [CandA: Go-MUON (PE5, lr=0.04, wd=0.25) + RowClip (c=4.0) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s3-candA-go-muon-lr004-rowclip-nanda1l-p113) | 101 | 1,200 | 6,200 |
| **Our recipe** · Hübler et al.’s optimizer + prior methods | [CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, c_ang=2e-3) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-angmuown-pe5-nanda1l-p113) | 101 | 1,200 | 6,200 |
| **Our variant** · Liang et al.’s optimizer + prior methods | [CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-cmuon-pe5-rowclip-nanda1l-p113) | 101 | 880 | 5,880 |
| **Prior baseline** · Chen et al. | [Lion + RowClip (c=4.0, lr=1e-3, wd=0.1, init=None) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s2-lion-rowclip-nanda1l-p113) | 101 | DNF | 15,000 |
| **Prior baseline** · Che | [Go-MUON (PolarExp-5, K=4, no-clip) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s2-go-muon-noclip-nanda1l-p113) | 101 | DNF | 10,000 |
| **Prior baseline** · Vyas et al. | [SOAP (lr=3e-3, wd=0.5) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s2-soap-nanda1l-p113) | 101 | 5,700 | 10,700 |
| **Prior baseline** · Jordan et al. | [Muon (PolarExp-5, lr=0.04, wd=0.2, aux=4e-3) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s2-muon-pe5-nanda1l-p113) | 101 | 2,200 | 7,200 |
| **Our recipe** · Che’s optimizer + prior methods | [Candidate A: Go-MUON (PolarExp-5, K=4) + RowClip (c=4.0) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s1-01-candA-go-muon-nanda1l-p113) | 101 | DNF | 10,000 |
<!-- AUTO:PUBLIC_MODELS:END -->

[Full collection](https://huggingface.co/collections/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformers-6b353ef13619b5aadca30a77) · [Model revisions and checkpoint hashes](reports/generated/hub.json)

## Poster and local dashboard

*The poster compares our recipes A and B with prior baselines by steps to target ↓. The dashboard replays our recipe B, which uses Hübler et al.’s AngularMuown. Look for higher held-out accuracy ↑ and lower held-out loss ↓.*

[![Conference poster](assets/publication/poster.png)](assets/publication/poster.pdf)

![Dashboard replay of an archived run](assets/publication/dashboard.png)

The [interactive explorer](https://burnycoder.github.io/faster-grokking-of-modular-addition-in-toy-transformer/) shows recorded results. The [local dashboard](ui/live_dashboard.html) also supports live events and checkpoint inference when served by FastAPI. The screenshot uses recorded data.

## Installation and reproducibility

Use [uv](https://docs.astral.sh/uv/) with Python 3.12. These commands create an isolated CPU environment on Windows. The [reproduction guide](docs/reproduction.md) covers other platforms, weight downloads, the live dashboard and training. The default training lock targets CUDA, so use the explicit CPU interpreter below for the audit.

```powershell
git clone https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer.git
Set-Location faster-grokking-of-modular-addition-in-toy-transformer
uv run --no-project --python 3.12 scripts/setup_cpu.py
$py = ".venv-audit\Scripts\python.exe"
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:FASTGROK_DEVICE = "cpu"
& $py -m pytest -q
& $py scripts/regenerate_all.py
```

The build reads stage files, checks each evaluation curve, groups settings, writes the tables and charts, and rebuilds the website and manuscript. It uses NumPy, SciPy, Matplotlib, Pillow, ReportLab and Playwright. The training code uses PyTorch, [NVIDIA’s Emerging Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers) and [the lucidrains implementation of Chen et al.’s Lion](https://github.com/lucidrains/lion-pytorch). No checkpoint is needed to regenerate reported results. Use the separate [endpoint check](scripts/check_endpoints.py) for fresh CPU scoring.

## Run matrix and next steps

| Phase | Main comparison | Status and details |
|---|---|---|
| Pilot | Our recipe A combines prior curvature weighting, polynomial polar approximation and clipping | [Completed, first hit only](reports/experiments/stage1/experiment.md) |
| Baselines | Prior optimizers and losses alongside our random-label control | [Recorded](reports/experiments/stage2/experiment.md) |
| Selection | Our one-layer recipes and prior baselines with different updates, decay and clipping | [Screened, selective seed repeats](reports/experiments/stage3/experiment.md) |
| Transfer | Two-layer addition, division, permutations and initialization | [Partial, including incomplete lower-data screening](reports/experiments/stage4/experiment.md) |
| Confirmation | Component ablations, paired comparisons, stability, timing and sensitivity | [Pending](reports/runs.md#future-experiments) |

See the [run matrix](reports/runs.md), [progress](reports/progress.md), [plan](reports/plan.md), [experiment files](reports/experiments/experiments.md), [lessons](reports/experiments/learnings.md) and [original registration](reports/preregistration.md). The [archive checks](reports/generated/archive.md) give the actual sample sizes, repeated setting and resource counters. The [pre-audit README](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer/blob/6e787db2fc44dc035f4628dce78a4bab738daaf8/README.md) preserves the historical narrative and original status estimates.

- [x] Record the pilot, initial controls, candidate screening and available transfer runs.
- [x] Reconstruct the recorded metrics and publish the [independent review](reports/reviews/record-verification.md) and [screening paper](reports/paper.pdf).
- [ ] Resolve the architecture and measurement choices in the [rerun instructions](reports/reviews/record-verification.md#handoff-for-retraining) before collecting comparable results.
- [ ] Finish the harder addition and full-batch screens with clearly versioned configurations.
- [ ] Run paired ablations, long-horizon stress and systems tests. Freeze comparisons before independent confirmation.
