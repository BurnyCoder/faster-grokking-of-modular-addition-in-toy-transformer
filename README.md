# Faster Grokking of Modular Addition in Toy Transformers

[Paper](reports/paper.pdf) · [Interactive results](https://burnycoder.github.io/faster-grokking-of-modular-addition-in-toy-transformer/) · [Independent review](reports/reviews/record-verification.md) · [Reproduce the study](docs/reproduction.md) · [Models](https://huggingface.co/collections/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformers-6b353ef13619b5aadca30a77)

## What did the models learn?

Imagine teaching a small network clock arithmetic using only part of the addition table. It may fit the examples it saw long before it can answer new questions. This delay is called [grokking](https://arxiv.org/abs/2201.02177). We asked whether changing the way the network updates its weights can shorten the wait.

**The answer depends on the network and how we measure speed.** On the one-layer model, the AngularMuown combination reached sustained high accuracy sooner than the selected Muon comparison. On the two-layer model trained on half the table, clipped Go-MUON took fewer [median updates than AngularMuown](reports/generated/stage4_power50_table.md) but [more training seconds](reports/generated/verification.md) to start the qualifying interval. The same seeds guided tuning and comparison. These are exploratory results.

**What needs retraining?** Our standard two-layer model computes attention on normalized inputs and adds its output to the original residual stream. [Power’s code](https://github.com/openai/grok/blob/3d64b1d8c1d595dd8ebdb7771998823f1b14c7b3/grok/transformer.py#L201-L236) normalizes after addition. [Grokfast](https://github.com/ironjr/grokfast/blob/93b2248e351d4bb9e4dda8ac32a6999b8970404b/main.py#L35-L40) adds attention to the normalized input. A separate experiment also scaled the readout. Historical minibatch runs lacked the requested training-accuracy trigger. The saved curves describe the local versions. A direct replication needs [new matched runs under one monitoring policy](reports/reviews/record-verification.md#handoff-for-retraining).

<!-- AUTO:VERIFICATION_TIME:START -->
**When could we tell it worked?** On one layer, AngularMuown and Muon took a median of 14.29 and 31.99 training seconds to start a qualifying interval. By the end of follow-up the order had reversed at 174.54 and 163.23 seconds. Both counters exclude separate evaluation and diagnostic work. Across all tasks, 59 of 98 runs that missed the sustained target still finished at or above 99% accuracy. [See the calculations and individual runs](reports/generated/verification.md).
<!-- AUTO:VERIFICATION_TIME:END -->

**What was checked?** The [independent reconstruction](reports/generated/verification.md) checks observed thresholds and held-out examples. The [archived endpoint measurements](reports/generated/endpoints.md) agree with saved final counts for the retained weights. A [selective CPU recheck](reports/reviews/method-fidelity.md) found that changing the Harmonic distance calculation left both saved models’ final decisions unchanged. The [nonfinite SGD run](results/stage3/S3-00_base_orthograd_sgd_lr0.1_mom0.9_s101.json) remains a failure. See the [monitoring limits](reports/generated/monitoring.md) and [hypothesis decisions](reports/reviews/record-verification.md#registered-questions).

![Illustrated summary of the research question, method and results](assets/publication/social.png)

[![Explore accuracy curves, seeds and predictions](assets/publication/explorer.png)](https://burnycoder.github.io/faster-grokking-of-modular-addition-in-toy-transformer/)

![Recorded learning curves on a common step axis](assets/publication/comparison.gif)

## How did the candidates compare?

<!-- AUTO:TLDR_VERDICT:START -->
The archive contains **269 screening runs** and 101,625 recorded evaluations. Of these runs, **171** met the sustained criterion, **98** did not and **56** fell below 95% after reaching 99% within budget. Numerical failures account for 1 of the non-finishers. A run can recover from a drop in accuracy and later qualify. All 171 early stops have a qualifying window. None of the archived runs used confirmation seeds. The archive supports screening comparisons. It cannot establish a state-of-the-art result.

| Task | Configuration | Sustained steps by seed | Median steps | Median seconds | Runs with collapse |
|---|---|---|---:|---:|---:|
| One layer · addition 30% | A · Go-MUON + clip | 1,200 / 1,440 / 2,200 | 1,440 | 75.90 | 0/3 |
| One layer · addition 30% | B · AngularMuown | 460 / 450 / 400 | 450 | 14.29 | 0/3 |
| One layer · addition 30% | Muon comparison | 1,190 / 1,680 / 910 | 1,190 | 31.99 | 0/3 |
| Two layers · addition 50% | A · Go-MUON + clip | 150 / 680 / 160 | 160 | 24.01 | 0/3 |
| Two layers · addition 50% | B · AngularMuown | 260 / 250 / 280 | 260 | 11.56 | 0/3 |
| Two layers · addition 50% | Muon comparison | 600 / 800 / 650 | 650 | 24.17 | 0/3 |
| Two layers · addition 30% | A · Go-MUON + clip | 5,150 / 4,100 | 4,625.0 | 393.49 | 1/2 |
| Two layers · addition 30% | B · AngularMuown | 1,520 / 1,130 | 1,325.0 | 56.87 | 0/2 |
| Two layers · addition 30% | Muon comparison | 4,950 / DNF | unresolved | unresolved | 0/2 |
| Division | A · Go-MUON + clip | 170 / 1,650 / 190 | 190 | 16.82 | 0/3 |
| Division | B · AngularMuown | 370 / 380 / 380 | 380 | 16.86 | 0/3 |
| Division | Muon comparison | 600 / 900 / 760 | 760 | 26.81 | 0/3 |
| Permutation composition | A · Go-MUON + clip | 340 / 1,270 / 400 | 400 | 36.48 | 0/3 |
| Permutation composition | B · AngularMuown | 580 / 430 / 550 | 550 | 25.84 | 0/3 |
| Permutation composition | Muon comparison | 2,250 / 2,400 / 2,200 | 2,250 | 80.06 | 0/3 |
<!-- AUTO:TLDR_VERDICT:END -->

Each row uses the same seed order (101, 102, 103). The 30% two-layer addition comparison has only the first two matched seeds. This table withholds medians if any selected seed did not finish. The stage figures and paper also show a median step when a strict majority qualified, ranking non-finishers last. DNF means the run never qualified by its search deadline. A collapse means accuracy fell below 95% after first reaching 99%. The seconds measure time to the qualifying start and exclude the later verification period.

**How much can we infer?** Even three wins out of three pairs leave large uncertainty. See the [paired differences, exact intervals and run links](reports/generated/paired.md), [all settings including failures](reports/generated/configurations.md) and [repeated-seed counterexample](reports/generated/archive.md). Further comparisons include SOAP, Lion, AdamW, the alternative losses, the random-label control and initialization variants. The local [EGD and clipping variants](reports/reviews/technical-audit.md#implementation-differences-in-the-controls) differ from the upstream comparison scripts.

- **Where A struggled.** On one-layer addition the clipped method lagged behind Muon and SOAP. The 30% two-layer screen includes a collapse in A and an unfinished Muon crossing. The raw curves show why the first crossing alone can mislead.
- **Where the task mattered.** The candidates also learned division and permutation composition, with large seed variation for A. The registered comparison against tuned AdamW is pending. A division rule is order-sensitive even though multiplication modulo a prime is commutative.
- **Where initialization mattered.** The exploratory three-matrix scaling and cosine readout gave very early crossings for Muon. Several settings, including AngularMuown with weight decay, failed. See [initialization results](reports/generated/stage4_track2_table.md), [division](reports/generated/stage4_moddiv_table.md) and [permutations](reports/generated/stage4_s5_table.md).

## Architecture and experimental pipeline

![Network architecture and optimizer interventions](assets/publication/architecture.png)

![Experimental setup, comparisons and evidence](assets/publication/experiment.png)

```mermaid
flowchart LR
    Data["GPU-Resident Algebraic Datasets\n(Nanda p=113 30%, Power p=97 50%/30%,\nS5 & Mod-Div Controls, Random-Label)"]
    Model["Local transformer variants\n(Nanda 1L ReLU no-LN | Power-style 2L Pre-LN GELU)"]
    Loss["Training loss\n(log1p-CE vs Stock fp32 CE vs StableMax / Harmonic / R2G)"]
    OptA["Candidate A [Ours]\nGo-MUON (Prior: Che 2026) + Polar Express (Prior: Amsel 2025)\n+ Per-Row L2 Clip (Prior: Volchkov 2026) + log1p-CE"]
    OptB["Candidate B [selected in screening]\nAngularMuown (Prior: Hubler 2026) + Polar Express\n+ log1p-CE (no clipping for the selected setting)"]
    Baselines["Reference methods and adaptations [Prior]\n(AdamW, Lion+Clip, Go-MUON SVD/noclip,\nMuon/Lean5, SOAP, OrthoGrad, Grokfast-EMA, EGD-RSVD)"]
    Eval["Stability-Aware Evaluator\n(T_sustained^99, W_sustained^99, FLOPs,\nPost-Grok Collapse Rate, DNF_tr / DNF_te)"]
    Mech["Exploratory diagnostics\n((k,k) Power Share, K_95, K in {5,10,20} Restricted Loss,\nFloat64 Probes, RMS/Spectral Norm, N_eff, cos(G,W))"]
    Out["Outputs and publication targets\n(results/ -> Tables, Figures, Paper PDF,\nLive Dashboard, GitHub Pages UI, HF Collection)"]

    Data --> Model --> Loss
    Loss --> OptA --> Eval
    Loss --> OptB --> Eval
    Loss --> Baselines --> Eval
    Eval --> Mech --> Out
```

---


## Research question and prior work

The project combines existing optimizer ideas in a common screening pipeline. It compares steps, recorded training time and later failures. The combination is the object of study. No priority claim or cross-paper speed record follows from these experiments.

[Nanda et al.](https://arxiv.org/abs/2301.05217) describe Fourier circuits in a modular-addition model. Related work proposes several ways to speed up that transition. Examples include amplifying persistent gradients (**Grokfast** `[Prior: Lee et al., 2024]` [arXiv](https://arxiv.org/abs/2405.20233)), addressing softmax rounding and radial gradient components (**StableMax & $`\perp`$Grad** `[Prior: Prieto et al., 2025]` [arXiv](https://arxiv.org/abs/2501.04697)), changing singular values of matrix updates (**Muon** `[Prior: Jordan 2024 / Wang 2026]` [arXiv](https://arxiv.org/abs/2607.20512), **Polar Express** `[Prior: Amsel et al., 2025]` [arXiv](https://arxiv.org/abs/2505.16932), **EGD** `[Prior: Saheb Pasand & Dohmatob, 2026]` [arXiv](https://arxiv.org/abs/2510.04930)), clipping each weight row's size (**Clip to Grok** `[Prior: Volchkov & Rivlin, 2026]` [GitHub](https://github.com/NiftyliuS/cliptogrok)), reducing cancellation in `float32` cross-entropy at the output head (**`log1p`-CE** `[Prior: Janati et al., 2026 / Barron et al., 2026]` [arXiv](https://arxiv.org/abs/2608.07436)), and adding second-order curvature weighting (**GO-MUON** `[Prior: Che, 2026]` [arXiv](https://arxiv.org/abs/2608.09763)).


The [literature review](reports/literature-review.md), [method comparison](reports/state-of-the-art-review.md) and [evaluation guide](reports/standardized-methods-review.md) cover the reference implementations, adaptations and differences in training budgets. The other comparison families include [SOAP](https://arxiv.org/abs/2409.11321), [Cautious optimizers](https://arxiv.org/abs/2411.16085), [Harmonic loss](https://arxiv.org/abs/2502.01628), R2G and gradient normalization. The [full run table](reports/generated/all_runs_table.md) includes losses, negative results and controls by run.

## How to read the experiment

**In everyday terms**, we ask the network to fill in missing entries of the clock table. Getting nearly all the answers right once may be temporary. We continue checking to see how long the score holds. Even an algorithm that learns in fewer updates can take longer if each update is expensive.

**In technical terms**, the one-layer network uses ReLU without LayerNorm and trains on the entire training split per update. The local two-layer network uses pre-LayerNorm, GELU and minibatches. The held-out entries come from a random split of ordered pairs. Sometimes the reverse pair is in training. Repeated evaluation and model selection make these development splits. See the [split builder](src/fastgrok/data.py) and [registered protocol](reports/preregistration.md).

The recorded screening event requires at least 99% held-out accuracy at every **sampled** evaluation across the specified follow-up. Brief dips between checks are possible. The recorded early stops differ from the planned full budget. The registered longer follow-up, causal ablations, paired confirmation and dedicated timing tests remain pending.

### Mathematical formulation

For each 2D hidden matrix $`W \in \mathbb{R}^{m \times n}`$, **Candidate A `[Ours]`** approximates Tong Che's matched curvature-weighted spectral oracle (**Go-MUON** `[Prior: Che, 2026]`, [arXiv:2608.09763](https://arxiv.org/abs/2608.09763) Eqs. 17–35) with lazy $K=4$ trace-normalized OAS-shrunk Kronecker factors $`P_A = \mathrm{OAS}(\widehat{A}_t)^{-1/4}`$ (sample-and-hold, no EMA) and $`P_B = \bar{B}_t^{-1/4}`$ (backward EMA $`\beta_B = 0.97`$).

```math
C_t = P_B \widehat{M}_t P_A, \qquad D_{0,t} = P_B \,\operatorname{PolarExpress}_{5}(C_t)\, P_A
```

```math
D_t = \sqrt{\max\!\left(1, \frac{m}{n}\right)} \cdot \frac{\sqrt{\min(m, n)}}{\Vert D_{0,t}\Vert _F} D_{0,t}
```

This formula describes nonzero directions away from the implementation's norm floor. Here OAS denotes shrinkage after dividing a nondegenerate Gram matrix by its mean diagonal. The local calculation floors eigenvalues before taking inverse fourth roots. Normalizing before smoothing changes the relative weight of past gradients compared with [Che, Eqs. 17–22](https://arxiv.org/pdf/2608.09763#page=5). The [optimizer](src/fastgrok/optimizers.py) forms Gram products in float32, uses float64 for shrinkage and the eigensolve, applies the backward moving average with coefficient $`\beta_B^K`$ at refreshes, and guards the zero direction.

Candidate A replaces an SVD-based polar factor with the five-step polynomial **Polar Express** `[Prior: Amsel et al., 2025]` ([arXiv:2505.16932](https://arxiv.org/abs/2505.16932)), and pairs the update with post-step per-row $`\ell_2`$ ball projection $`\mathbf{w}_i \leftarrow \mathbf{w}_i \min(1, c/\Vert \mathbf{w}_i\Vert _2)`$ (`init_norm=None` in Track 1A with matching initialization intended within a seed; `[Prior: Volchkov & Rivlin, 2026]` [GitHub](https://github.com/NiftyliuS/cliptogrok)) and cancellation-resistant cross-entropy $`\mathcal{L} = \operatorname{softplus}(\operatorname{logsumexp}_{j \neq y}(z_j - z_y))`$ ([Barron et al.](https://arxiv.org/abs/2610.31642), [Janati et al.](https://arxiv.org/abs/2608.07436) and [local implementation](src/fastgrok/losses.py)) which gives $`\mathbf{1}^\top \nabla_z \mathcal{L} = 0`$ in exact arithmetic, subject to rounding in floating point. **Candidate B** came from a screen of curvature-free spectral matrix-sign optimizers (`Muon` `[Prior: Jordan 2024]`, `NorMuon` `[Prior: Li 2025]`, `MuonHyperball` `[Prior: Emerging-Optimizers]`, `AngularMuown` `[Prior: Hübler 2026]`, and our `C-Muon` with rescaled mask and unscaled decay, adapting [Liang et al.](https://arxiv.org/abs/2411.16085)) with Polar Express and `log1p`-CE. This led to **AngularMuown + Polar Express 5 + `log1p`-CE** as the screening choice. Separate controls used [Harmonic loss](https://arxiv.org/abs/2502.01628) and a [local adaptation of R2G](reports/reviews/method-fidelity.md).

---

## Glossary of Key Terms (Layman + Expert)

| Term | Layman Explanation | Expert Definition |
| :--- | :--- | :--- |
| **Grokking** | Suddenly generalizing to unseen test problems long after memorizing the training set. | Delayed improvement on held-out examples after strong fitting of the training set ([Power et al., 2022](https://arxiv.org/abs/2201.02177)). |
| **Sustained accuracy ($`T_{\text{sustained}}^{99}`$)** | The first observed success that holds through the specified follow-up. | Earliest step $`t \le \text{search\_budget}`$ with held-out accuracy $`\ge 99\%`$ that stays $`\ge 99\%`$ at every evaluation across $`[t, t + H_{\min}]`$ ($`H_{\min} = 10{,}000`$ confirmatory, see [registration §4](reports/preregistration.md#4-exact-metrics-evaluation-cadence--stability-protocol)). |
| **Softmax Collapse (SC)** | Rounding at high confidence can erase small contributions to the softmax denominator. | Floating-point absorption in `float32` $`\log\sum_j e^{z_j}`$ can alter tiny gradients. The numerical effect and a later accuracy drop are different observations ([Prieto et al., 2025](https://arxiv.org/abs/2501.04697); [Janati et al., 2026](https://arxiv.org/abs/2608.07436)). |
| **Polar Orthogonalization (`Muon` / `Polar Express`)** `[Prior: Jordan 2024 / Amsel 2025]` | Balancing the matrix update by changing its singular values. | Replacing momentum matrix $`M = U\Sigma V^\top`$ with an approximation of its polar factor $`UV^\top`$ via GPU matmul minimax polynomials ([Amsel et al., 2025](https://arxiv.org/abs/2505.16932)). |
| **GO-MUON** `[Prior: Che 2026]` | A curvature-aware version of Muon that scales input/output geometry before balancing directions. | Matched spectral oracle $`D_0 = P_B \operatorname{Polar}(P_B \widehat{M} P_A) P_A`$ using lazy $K=4$ OAS-shrunk Kronecker K-FAC inverse fourth roots and Frobenius grafting ([Che, 2026](https://arxiv.org/abs/2608.09763)). |
| **AngularMuown adaptation** `[Prior: Hübler 2026]` | Separates learning each neuron's *direction* (with a scheduled multiplier on the direction update) from its *scale* (Adam). | Row-oblique manifold optimizer $`W = \operatorname{Diag}(g)U`$ projecting the gradient onto the row tangent spaces before momentum and Polar Express, then renormalizing the updated rows with angular decay $`\kappa_t = (1+c(t-t_w)_+)^{-p}`$ and updating $g$ at a fixed auxiliary rate with Adam and decoupled decay ([Hübler et al., 2026](https://arxiv.org/abs/2606.23637)); composed with PE5 + `log1p`-CE as our **Candidate B `[Ours]`**. |
| **Per-Row $`\ell_2`$ Weight Norm Clipping** `[Prior: Volchkov & Rivlin 2026]` | Capping each neuron's weight length every step to constrain weight magnitudes. | Post-step Euclidean ball projection $`\mathbf{w}_{\text{row}} \leftarrow \mathbf{w}_{\text{row}}\min(1, c/\Vert \mathbf{w}_{\text{row}}\Vert _2)`$ for the selected rows, optionally with weight decay ([Volchkov & Rivlin, 2026](https://github.com/NiftyliuS/cliptogrok)). |
| **Naïve Loss Minimization (NLM) & $`\perp`$Grad** `[Prior: Prieto 2025]` | Pushing confidence higher just by stretching existing weights instead of learning better rules; $`\perp`$Grad removes that stretch. | Radial gradient component parallel to weights $`\frac{\langle g,w\rangle}{\Vert w\Vert ^2}w`$; $`\perp`$Grad projects gradients orthogonal to $w$ ([Prieto et al., 2025](https://arxiv.org/abs/2501.04697)). |
| **2D DFT `(k,k)` Power Share & `K_95`** | Measuring how much of the variation in model scores follows waves that depend only on the sum modulo the table size. | Fraction of non-DC 2D Fourier logit power on the task-aligned `(k,k)` diagonal plus exploratory `K_95` (historical search can miss earlier successes, see the [endpoint check](reports/generated/endpoints.md)) and prefix restricted/excluded loss at `K ∈ {5, 10, 20}` ([Nanda et al., 2023](https://arxiv.org/abs/2301.05217); [Janati et al., 2026](https://arxiv.org/abs/2608.07436)). |

---

## Results & Visualizations (Auto-Generated from `results/`)

![Cross-task performance, timing and initialization variants](assets/stage4_generalization_controls.png)

![Three-seed screening and descriptive Fourier diagnostics](assets/stage3_selection_gate.png)

![Stage 2 Baselines & Controls Comparison](assets/stage2_baselines_comparison.png)

![Stage 1 Pilot Diagnostics](assets/stage1_pilot_diagnostics.png)

### Stage 4 screening on the local two-layer model $p=97$ (`50% BS=512`, Track 1A `init_norm=None`, Auto-Generated from `results/`)

<!-- AUTO:STAGE4_PROGRESS:START -->
The addition comparison below uses the local pre-LayerNorm model. The same held-out pairs guided selection and evaluation. The shorter follow-up and absence of independent confirmation limit all comparisons.
<!-- AUTO:STAGE4_PROGRESS:END -->

<!-- AUTO:STAGE4_POWER50_TABLE:START -->
| Task · train share · track | Setting | Seeds | Sustained steps | Budget + window | Restricted mean | Median seconds¹ | DNF | Runs with collapse |
|---|---|---|---|---:|---:|---:|---:|---:|
| mod_add_power · 50% · 1A | AdamW (lr=1e-3, wd=1.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW (lr=3e-3, wd=1.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW (lr=3e-3, wd=2.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW (lr=3e-3, wd=3.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW + RowClip (c=1.75, lr=1e-3, wd=1.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW + RowClip (c=1.75, lr=3e-3, wd=1.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW + RowClip (c=1.75, lr=3e-3, wd=2.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | Go-MUON (PE5, K=4, lr=0.02, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 1,770 / DNF / 160 | 6,000 + 5,000 | 2,643.3 | — | 1 | 1 |
| mod_add_power · 50% · 1A | Grokfast-EMA (a=0.98, l=2.0) + AdamW (lr=1e-3, wd=1.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | Lion (no-clip, lr=3e-4, wd=1.0) + log1p-CE | 101 | 3,650 | 6,000 + 5,000 | 3,650.0 | 70.59 | 0 | 0 |
| mod_add_power · 50% · 1A | Lion + RowClip (c=1.75, lr=1e-3, wd=0.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | Lion + RowClip (c=1.75, lr=1e-3, wd=0.1, init=None) + log1p-CE | 101 / 102 / 103 | 3,500 / DNF / 3,250 | 6,000 + 5,000 | 4,250.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | Lion + RowClip (c=2.0, lr=1e-3, wd=0.0, init=None) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | Muon (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 600 / 800 / 650 | 6,000 + 5,000 | 683.3 | 24.17 | 0 | 0 |
| mod_add_power · 50% · 1A | Muon (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | 101 | 1,630 | 6,000 + 5,000 | 1,630.0 | 67.64 | 0 | 0 |
| mod_add_power · 50% · 1A | Muon (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | 1,430 | 6,000 + 5,000 | 1,430.0 | 55.74 | 0 | 0 |
| mod_add_power · 50% · 1A | Muon (PE5, lr=0.10, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | OrthoGrad + AdamW (lr=3e-3, wd=0) + log1p-CE | 101 | 3,300 | 6,000 + 5,000 | 3,300.0 | 101.86 | 0 | 1 |
| mod_add_power · 50% · 1A | SOAP (lr=1e-3, wd=1.0, aux_wd=1.0) + log1p-CE | 101 | 5,350 | 6,000 + 5,000 | 5,350.0 | 580.85 | 0 | 1 |
| mod_add_power · 50% · 1A | SOAP (lr=3e-3, wd=1.0, aux_wd=1.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | CandA: Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | 101 / 102 / 103 | 150 / 680 / 160 | 6,000 + 5,000 | 330.0 | 24.01 | 0 | 0 |
| mod_add_power · 50% · 1A | CandB: AngularMuown (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 | 1,380 | 6,000 + 5,000 | 1,380.0 | 64.56 | 0 | 0 |
| mod_add_power · 50% · 1A | CandB: AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 260 / 250 / 280 | 6,000 + 5,000 | 263.3 | 11.56 | 0 | 0 |
| mod_add_power · 50% · 1A | CandB: AngularMuown (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | 101 | 270 | 6,000 + 5,000 | 270.0 | 14.91 | 0 | 0 |
| mod_add_power · 50% · 1A | CandB: AngularMuown (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 270 / 250 / 290 | 6,000 + 5,000 | 270.0 | 12.80 | 0 | 0 |
| mod_add_power · 50% · 1A | CandB: AngularMuown (PE5, lr=0.10, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | 310 | 6,000 + 5,000 | 310.0 | 15.61 | 0 | 0 |
| mod_add_power · 50% · 1A | CandB: AngularMuown (PE5, lr=0.10, wd=0.50, aux=4e-3, Nanda transfer) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | Candidate B alternative: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 | 1,700 | 6,000 + 5,000 | 1,700.0 | 78.04 | 0 | 0 |
| mod_add_power · 50% · 1A | Candidate B alternative: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.03, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 / 102 / 103 | 890 / 1,030 / 1,480 | 6,000 + 5,000 | 1,133.3 | 42.20 | 0 | 0 |
| mod_add_power · 50% · 1A | Candidate B alternative: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | 101 | 2,750 | 6,000 + 5,000 | 2,750.0 | 114.40 | 0 | 0 |
| mod_add_power · 50% · 1A | Candidate B alternative: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | 2,000 | 6,000 + 5,000 | 2,000.0 | 90.89 | 0 | 0 |
| mod_add_power · 50% · 1A | AdamW (lr=1e-3, wd=0.1) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | AdamW (lr=1e-3, wd=0.3) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW (lr=1e-3, wd=0.5) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 1 |
| mod_add_power · 50% · 1A | AdamW (lr=3e-4, wd=0.5) + log1p-CE | 101 | DNF | 6,000 + 5,000 | 6,000.0 | — | 1 | 0 |
| mod_add_power · 50% · 1A | Muon (PE5, lr=0.02, wd=0.10, aux=1e-3, no-clip) + log1p-CE | 101 | 630 | 6,000 + 5,000 | 630.0 | 22.70 | 0 | 0 |
| mod_add_power · 50% · 1A | Muon (PE5, lr=0.03, wd=0.25, aux=1e-3, no-clip) + log1p-CE | 101 | 1,440 | 6,000 + 5,000 | 1,440.0 | 57.32 | 0 | 0 |

¹ Seconds to the qualifying start are summarized only for groups in which every run qualified. DNF means no recorded sustained crossing within budget. Restricted means count such runs at the search deadline. Repeated settings on one seed do not give independent samples.
<!-- AUTO:STAGE4_POWER50_TABLE:END -->

### Stage 3 selection (Auto-Generated from `results/`)

<!-- AUTO:STAGE3_SUMMARY:START -->
The table below shows selected screening groups. The ranking is exploratory. Some groups pool settings across stages. For all configurations, including those without a full seed triplet, see the configuration table.
<!-- AUTO:STAGE3_SUMMARY:END -->

### Selected screening triplets on one-layer addition

Origin identifies the method or local combination. Hyperparameters and the displayed ranking come from the [local configurations](reports/generated/configurations.md).

<!-- AUTO:STAGE3_3SEED_TABLE:START -->
| Rank | Origin | Method (`log1p`-CE unless noted; Nanda 1L `p=113` 30%, `10k+5k`) | `s101 / s102 / s103` `T_s99` | Median `T_s99` | Mean `T_s99` | Median `W_s99` | Collapsed Seeds | Median `N_eff` / `cfam` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Ours** (`Cand B`: AngularMuown+PE5+log1p) | Selected B: AngularMuown (PE5, lr=0.10, wd=0.50, no-clip) | `460 / 450 / 400` | **450** | 436.7 | **14.29 s** | `0/3` | `2.6` / `98.9%` |
| 2 | **Ours** (`Cand B` pool: AngularMuown+PE5) | CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.35, no-clip) | `470 / 630 / 480` | **480** | 526.7 | **14.83 s** | `0/3` | `1.9` / `99.0%` |
| 3 | **Ours** (`Cand B` pool: C-Muon+PE5) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50, no-clip) | `600 / 1,050 / 580` | **600** | 743.3 | **18.07 s** | `0/3` | `6.7` / `88.3%` |
| 4 | **Ours** (`Cand B` pool: AngularMuown+PE5) | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.50, no-clip) | `650 / 990 / 480` | **650** | 706.7 | **19.46 s** | `0/3` | `3.0` / `99.2%` |
| 5 | **Ours** (`Cand B` pool: AngularMuown+PE5) | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, no-clip) | `1,200 / 810 / 800` | **810** | 936.7 | **24.07 s** | `0/3` | `1.9` / `99.0%` |
| 6 | **Ours** (`Cand B` pool: C-Muon+PE5) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25, no-clip) | `810 / 790 / 1,480` | **810** | 1,026.7 | **24.49 s** | `0/3` | `7.8` / `96.0%` |
| 7 | **Ours** (`Cand B` pool: C-Muon+PE5) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25) + RowClip c=4 | `880 / 920 / 990` | **920** | 930.0 | **26.38 s** | `0/3` | `6.2` / `96.0%` |
| 8 | **Ours** (`Cand B` pool: C-Muon+PE5) | CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50) + RowClip c=4 | `1,030 / 650 / 1,180` | **1,030** | 953.3 | **30.58 s** | `0/3` | `7.2` / `83.8%` |
| 9 | Prior (`Jordan 2024 / Janati 2026`) | Selected baseline: Muon (PE5, lr=0.10, wd=0.50, no-clip) | `1,190 / 1,680 / 910` | **1,190** | 1,260.0 | **31.99 s** | `0/3` | `55.9` / `40.2%` |
| 10 | Prior (`Vyas 2024`) | Baseline: SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) | `1,200 / 1,070 / 1,230` | **1,200** | 1,166.7 | **65.88 s** | `0/3` | `5.0` / `84.9%` |
| 11 | Prior (`Jordan 2024 / Janati 2026`) | Baseline: Muon (PE5, lr=0.06, wd=0.50, no-clip) | `1,440 / 1,890 / 1,200` | **1,440** | 1,510.0 | **38.17 s** | `0/3` | `55.8` / `39.6%` |
| 12 | **Ours** (`Cand A`: Go-MUON+PE5+Clip+log1p) | Selected A: Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip c=4 | `1,200 / 1,440 / 2,200` | **1,440** | 1,613.3 | **75.90 s** | `0/3` | `55.1` / `52.0%` |
| 13 | Prior (`Jordan 2024 / Janati 2026`) | Baseline: Muon (PE5, lr=0.06, wd=0.25, no-clip) | `1,440 / 2,100 / 1,370` | **1,440** | 1,636.7 | **35.55 s** | `0/3` | `55.9` / `58.2%` |
| 14 | **Ours** (`Cand A` no-clip alt: Go-MUON+PE5) | CandA Alt: Go-MUON (PE5, K=4, lr=0.04, wd=0.20, no-clip) | `1,030 / 1,520 / 1,590` | **1,520** | 1,380.0 | **76.84 s** | `0/3` | `54.8` / `55.0%` |
| 15 | Control (loss precision) | Precision control: Muon (PE5, lr=0.04, wd=0.2) + CE on float64-cast logits | `2,050 / 2,600 / 2,200` | **2,200** | 2,283.3 | **58.69 s** | `0/3` | `47.0` / `—` |
| 16 | Control (loss precision) | Precision control: Muon (PE5, lr=0.04, wd=0.2) + log1p-CE | `2,200 / 3,050 / 2,150` | **2,200** | 2,466.7 | **62.22 s** | `0/3` | `48.3` / `—` |
| 17 | Prior (`AdamW + Volchkov & Rivlin 2026`) | Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0) | `3,900 / 2,800 / 2,350` | **2,800** | 3,016.7 | **36.03 s** | `0/3` | `2.1` / `99.9%` |
| 18 | AdamW (local settings) | Baseline: AdamW (lr=3e-3, wd=2.0) | `9,650 / 2,850 / DNF` | **9,650** | unresolved | **unresolved** | `2/3` | `2.2` / `99.7%` |
| 19 | Prior (`AdamW + Volchkov & Rivlin 2026`) | Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0) | `2,450 / DNF / DNF` | **DNF** | unresolved | **unresolved** | `2/3` | `1.4` / `—` |
| 20 | AdamW (local settings) | Baseline: AdamW (lr=3e-3, wd=3.0) | `3,100 / DNF / DNF` | **DNF** | unresolved | **unresolved** | `2/3` | `1.6` / `—` |

T_s99 is the start step of a sustained 99% interval. W_s99 is the recorded time to that step in seconds. DNF means no qualifying interval within budget. The order uses median step, number of seeds with a collapse, mean step and median training time. Non-finishers rank at budget + 1. The mean step and median time require all three observations. N_eff uses uncentered Fourier power. A dash for cfam means at least one seed lacks a class-centered addition-family power share.
<!-- AUTO:STAGE3_3SEED_TABLE:END -->

*Full auto-generated table of all official Stage 1–4 runs is archived in [`reports/generated/all_runs_table.md`](reports/generated/all_runs_table.md) and [`reports/experiments/experiments.md`](reports/experiments/experiments.md).*

### Concrete Side-by-Side Held-Out Predictions vs. Ground Truth (`Cand B [Ours]` vs. `Cand A [Ours]` vs. `SOAP [Prior: Vyas 2024]` vs. `Random-Label [Control]`)

<!-- AUTO:STAGE1_SAMPLES:START -->
| Operands | Addition target | B · AngularMuown | A · Go-MUON + clip | SOAP | Random-label prediction vs its target |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `41 + 81 (mod 113)` | `9` | `9` (`>0.999`, OK) | `9` (`>0.999`, OK) | `9` (`>0.999`, OK) | `67` vs `32` (`0.845`, MISS) |
| `16 + 33 (mod 113)` | `49` | `49` (`>0.999`, OK) | `49` (`>0.999`, OK) | `49` (`0.999`, OK) | `95` vs `78` (`0.563`, MISS) |
| `94 + 13 (mod 113)` | `107` | `107` (`>0.999`, OK) | `107` (`0.994`, OK) | `107` (`>0.999`, OK) | `1` vs `107` (`0.808`, MISS) |
| `39 + 21 (mod 113)` | `60` | `60` (`>0.999`, OK) | `60` (`0.773`, OK) | `60` (`0.998`, OK) | `62` vs `30` (`0.414`, MISS) |
| `45 + 18 (mod 113)` | `63` | `63` (`>0.999`, OK) | `63` (`>0.999`, OK) | `63` (`>0.999`, OK) | `91` vs `70` (`0.902`, MISS) |
<!-- AUTO:STAGE1_SAMPLES:END -->

### Published checkpoints

Each link represents one seed. The last two columns distinguish the start of sustained accuracy from the update at which the weights were saved. All comparison settings come from the [local search](reports/generated/configurations.md).

<!-- AUTO:PUBLIC_MODELS:START -->
| Checkpoint and settings | Seed | Sustained start | Saved update |
|---|---:|---:|---:|
| [Local two-layer model 30% BS=512: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candA-go-muon-pe5-clip175-power2l-p97-30pct) | 101 | 5,150 | 10,150 |
| [Local two-layer model 30% BS=512: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candB-angmuown-pe5-power2l-p97-30pct) | 101 | 1,520 | 6,520 |
| [S5: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candB-angmuown-pe5-s5) | 101 | 580 | 5,580 |
| [S5: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candA-go-muon-pe5-clip175-s5) | 101 | 340 | 5,340 |
| [Mod-Div p=97: CandB AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candB-angmuown-pe5-moddiv-p97) | 101 | 370 | 5,370 |
| [Mod-Div p=97: CandA Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip (c=1.75) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candA-go-muon-pe5-clip175-moddiv-p97) | 101 | 170 | 5,170 |
| [Muon (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-base-muon-pe5-power2l-p97) | 102 | 800 | 5,800 |
| [CandA: Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candA-go-muon-pe5-clip175-power2l-p97) | 102 | 680 | 5,680 |
| [CandB: AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3, no-clip) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s4-candB-angmuown-pe5-power2l-p97) | 102 | 250 | 5,250 |
| [CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.50, c_ang=2e-3) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-angmuown-pe5-lr010-wd05-nanda1l-p113) | 101 | 460 | 5,460 |
| [SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s3-base-soap-wd3-nanda1l-p113) | 101 | 1,200 | 6,200 |
| [CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.50, no-clip) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-cmuon-pe5-wd05-noclip-nanda1l-p113) | 101 | 600 | 5,600 |
| [CandA: Go-MUON (PE5, lr=0.04, wd=0.25) + RowClip (c=4.0) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s3-candA-go-muon-lr004-rowclip-nanda1l-p113) | 101 | 1,200 | 6,200 |
| [CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, c_ang=2e-3) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-angmuown-pe5-nanda1l-p113) | 101 | 1,200 | 6,200 |
| [CandB-Pool: C-Muon (mask rescaled, decay unscaled) (PE5, lr=0.06, wd=0.25) + RowClip (c=4.0) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-cmuon-pe5-rowclip-nanda1l-p113) | 101 | 880 | 5,880 |
| [Lion + RowClip (c=4.0, lr=1e-3, wd=0.1, init=None) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s2-lion-rowclip-nanda1l-p113) | 101 | DNF | 15,000 |
| [Go-MUON (PolarExp-5, K=4, no-clip) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s2-go-muon-noclip-nanda1l-p113) | 101 | DNF | 10,000 |
| [SOAP (lr=3e-3, wd=0.5) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s2-soap-nanda1l-p113) | 101 | 5,700 | 10,700 |
| [Muon (PolarExp-5, lr=0.04, wd=0.2, aux=4e-3) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s2-muon-pe5-nanda1l-p113) | 101 | 2,200 | 7,200 |
| [Candidate A: Go-MUON (PolarExp-5, K=4) + RowClip (c=4.0) + log1p-CE](https://huggingface.co/BurnyCoder/fastgrok-s1-01-candA-go-muon-nanda1l-p113) | 101 | DNF | 10,000 |
<!-- AUTO:PUBLIC_MODELS:END -->

[Full collection](https://huggingface.co/collections/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformers-6b353ef13619b5aadca30a77) · [Model revisions and checkpoint hashes](reports/generated/hub.json)

## Poster and local dashboard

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

The build reads stage files, checks each evaluation curve, groups settings, writes the tables and charts, and rebuilds the website and manuscript. It uses NumPy, SciPy, Matplotlib, Pillow, ReportLab and Playwright. The training code uses PyTorch, [Emerging Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers) and [Lion](https://github.com/lucidrains/lion-pytorch). No checkpoint is needed to regenerate reported results. Use the separate [endpoint check](scripts/check_endpoints.py) for fresh CPU scoring.

## Run matrix and next steps

| Phase | Main comparison | Status and details |
|---|---|---|
| Pilot | Curvature weighting, polynomial polar factor and clipping | [Completed, first hit only](reports/experiments/stage1/experiment.md) |
| Baselines | Single-seed optimizer, loss and random-label controls | [Recorded](reports/experiments/stage2/experiment.md) |
| Selection | One-layer update, decay and clipping comparisons | [Screened, selective seed repeats](reports/experiments/stage3/experiment.md) |
| Transfer | Two-layer addition, division, permutations and initialization | [Partial, including incomplete lower-data screening](reports/experiments/stage4/experiment.md) |
| Confirmation | Component ablations, paired comparisons, stability, timing and sensitivity | [Pending](reports/runs.md#future-experiments) |

See the [run matrix](reports/runs.md), [progress](reports/progress.md), [plan](reports/plan.md), [experiment files](reports/experiments/experiments.md), [lessons](reports/experiments/learnings.md) and [original registration](reports/preregistration.md). The [archive checks](reports/generated/archive.md) give the actual sample sizes, repeated setting and resource counters. The [pre-audit README](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer/blob/6e787db2fc44dc035f4628dce78a4bab738daaf8/README.md) preserves the historical narrative and original status estimates.

- [x] Record the pilot, initial controls, candidate screening and available transfer runs.
- [x] Reconstruct the recorded metrics and publish the [independent review](reports/reviews/record-verification.md) and [screening paper](reports/paper.pdf).
- [ ] Resolve the architecture and measurement choices in the [rerun instructions](reports/reviews/record-verification.md#handoff-for-retraining) before collecting comparable results.
- [ ] Finish the harder addition and full-batch screens with clearly versioned configurations.
- [ ] Run paired ablations, long-horizon stress and systems tests. Freeze comparisons before independent confirmation.
