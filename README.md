# Faster Grokking of Modular Addition in Toy Transformers

> **Status: Stages 1 & 2 Complete (`29` Official Runs on `seed=101`, Synced to Hugging Face) — Entering Stage 3 (Candidate B Screening Pool & Track 1B).** Pre-registration ([`reports/preregistration.md`](reports/preregistration.md)) was pushed prior to any experimental runs, and Independent Adversarial Reviews #1–#4 passed. All tables, metrics, and figures below are auto-generated directly from `results/` via [`scripts/regenerate_all.py`](scripts/regenerate_all.py) (zero hand-typed numbers).

---

## Layman Summary

When you train a small neural network (a "toy Transformer") to do clock arithmetic—like adding two numbers on a 113-hour clock, $(a + b) \bmod 113$—something weird happens. At first, the model simply **memorizes** the training examples like flashcards and scores near 0% on unseen test problems. Then, if you keep training for tens of thousands of extra steps where *nothing seems to happen*, the model suddenly has a "lightbulb moment" and jumps to near-100% accuracy on unseen problems. Researchers call this delayed generalization **grokking** ([Power et al., 2022](https://arxiv.org/abs/2201.02177)).

Why does it take so long? Earlier research reverse-engineered the network and discovered that memorizing uses messy, giant lookup weights, whereas true understanding uses clean circular wave patterns (Fourier circuits; [Nanda et al., 2023](https://arxiv.org/abs/2301.05217)). Between 2024 and 2026, researchers discovered several ways to speed up that lightbulb moment: filtering slow gradients ([Grokfast](https://arxiv.org/abs/2405.20233)), stopping floating-point softmax glitches and radial weight inflation ([StableMax & $\perp$Grad](https://arxiv.org/abs/2501.04697)), equalizing update speeds across matrix directions ([Muon](https://arxiv.org/abs/2504.16041), [Polar Express](https://arxiv.org/abs/2505.16932), [EGD](https://arxiv.org/abs/2510.04930), [Active Ingredient in Muon](https://arxiv.org/abs/2607.20512)), clipping each weight row's size ([Clip to Grok](https://github.com/NiftyliuS/cliptogrok)), fixing silent `float32` cross-entropy crashes at the output head ([Janati et al., 2026](https://arxiv.org/abs/2608.07436)), and adding second-order curvature weighting ([GO-MUON](https://arxiv.org/abs/2608.09763)).

**Our goal** is to put the fastest existing methods head-to-head on identical, fair, leakage-free toy Transformer benchmarks—and then **beat the state of the art** in both **number of training steps** and **real GPU wall-clock seconds** without cheating via task-specific architecture shortcuts. We test two primary combinations built directly from verified scientific components:
1. **Candidate A:** Curvature-weighted spectral updates ([**Go-MUON**](https://arxiv.org/abs/2608.09763)) accelerated with 5-step [**Polar Express**](https://arxiv.org/abs/2505.16932) (instead of slow exact SVD), stabilized with cancellation-resistant [**`log1p` Cross-Entropy**](https://arxiv.org/abs/2610.31642) (to cure Go-MUON's post-grokking collapse), and paired with [per-row $\ell_2$ weight norm clipping](https://github.com/NiftyliuS/cliptogrok) (`init_norm=None` in Track 1A).
2. **Candidate B:** Curvature-free matrix-sign orthogonalization (`Muon` / `NorMuon` / `MuonHyperball` / `AngularMuown` / unscaled `C-Muon`, single winner selected on `{101..103}`) with **Polar Express**, **per-row $\ell_2$ weight norm clipping** (`init_norm=None`), and **`log1p` Cross-Entropy**, running inside a 100% GPU-resident / `CUDAGraph` training loop.

To prove our speedups are genuinely algorithmic and not an addition-only trick, we verify every winner against properly tuned **Goldilocks-zone AdamW** baselines, a **random-label anti-leakage control**, and **non-commutative negative controls** ($S_5$ permutation composition and modular division $\bmod 97$).

---

## Architecture & Experimental Pipeline

```mermaid
flowchart LR
    Data["GPU-Resident Algebraic Datasets\n(Nanda p=113 30%, Power p=97 50%/30%,\nS5 & Mod-Div Controls, Random-Label)"]
    Model["Unmodified Canonical Toy Transformers\n(Nanda 1L ReLU no-LN | Power 2L Pre-LN GELU)"]
    Loss["Numerically Verified Loss\n(log1p-CE vs Stock fp32 CE vs StableMax / Harmonic / R2G)"]
    OptA["Candidate A\nGo-MUON (Lazy OAS K-FAC K=4 + Polar Express)\n+ Per-Row L2 Clip + log1p-CE"]
    OptB["Candidate B\nCurvature-Free Spectral Winner (Polar Express)\n+ Per-Row L2 Clip + log1p-CE"]
    Baselines["Reproduced SoTA Baselines\n(Goldilocks AdamW, Lion+Clip, Go-MUON SVD/noclip,\nMuon/Lean5, SOAP, OrthoGrad, Grokfast-EMA, EGD-RSVD)"]
    Eval["Stability-Aware Evaluator\n(T_sustained^99, W_sustained^99, FLOPs,\nPost-Grok Collapse Rate, DNF_tr / DNF_te)"]
    Mech["Orbit-Safe Mechanistic Diagnostics\n((k,k) Power Share, K_95, K in {5,10,20} Restricted Loss,\nFloat64 Probes, RMS/Spectral Norm, N_eff, cos(G,W))"]
    Out["Automated Regeneration\n(results/ -> Tables, Figures, Paper PDF,\nLive Dashboard, GitHub Pages UI, HF Collection)"]

    Data --> Model --> Loss
    Loss --> OptA --> Eval
    Loss --> OptB --> Eval
    Loss --> Baselines --> Eval
    Eval --> Mech --> Out
```

---

## Research Question, Motivation & Novelty

- **Research Question:** What combination of spectral/curvature-aware optimization, weight-norm control, numerical cross-entropy accuracy, and GPU-resident execution achieves the fastest **sustained** grokking ($T_{\text{sustained}}^{99}$ steps and $W_{\text{sustained}}^{99}$ wall-clock seconds) on frozen canonical toy Transformers without post-grokking collapse or commutativity shortcuts?
- **Why Prior Work Leaves Speed on the Table:**
  - **GO-MUON** ([Che, 2026](https://arxiv.org/abs/2608.09763)) reaches 99% in **220–290 full-batch steps** on mod 103/107, but only on 1 seed, with slow exact SVD every step, and **suffers post-grokking collapse** (dropping $<99\%$ as late as step 4,470).
  - **Clip to Grok** ([Volchkov & Rivlin, 2026](https://github.com/NiftyliuS/cliptogrok)) hits **570 steps** on `add-p97` and **1,348 steps** on $S_5$ using elementwise `Lion + Per-Row L2 Clip`, but never tested matrix-sign orthogonalization (`Muon`/`Polar Express`/`GO-MUON`), compared against a weak `AdamW (wd=0.01)` baseline, and exhibited readout-head oscillations.
  - **Muon + `log1p`-CE** ([Janati et al., 2026](https://arxiv.org/abs/2608.07436)) cures Muon's 9/9 post-grokking collapses (0/5 failures over 100k steps), but has not been united with GO-MUON curvature pullbacks, Polar Express, or per-row $\ell_2$ norm clipping.
  - Reference PyTorch scripts incur massive unnecessary GPU wall-clock overhead via per-step CPU–GPU transfers, `.item()` host stalls, and eager uncompiled micro-kernels.
- **Novel Contributions:**
  1. First controlled, Goldilocks-tuned, multi-seed ($N=20$ paired confirmation seeds `{0..19}`, strictly disjoint from screening seeds `{101..105}`) head-to-head benchmark uniting **all** 2022–2026 fast-grokking families (`Go-MUON`, `Lion+Clip`, `Muon`/`Lean5`, `NorMuon`, `MuonHyperball`, `AngularMuown`, `SOAP`, `OrthoGrad`, `StableMax`, `Grokfast-EMA`, `EGD-RSVD`, `GradNorm`, `C-AdamW`/`C-Muon`, `Harmonic`, `R2G`, and tuned `AdamW`) on both canonical toy Transformer benchmarks (**Nanda 1L $p=113$** and **Power 2L $p=97$**) plus **$S_5$ / modular division** controls.
  2. Uniting **GO-MUON + 5-step Polar Express + cancellation-resistant `log1p`-CE + Per-Row $\ell_2$ Weight Norm Clipping** (and curvature-free **Muon/NorMuon + RowClip + OrthoGrad + `log1p`-CE**) to simultaneously achieve SoTA sustained steps, zero post-grokking collapse, and SoTA GPU wall-clock latency via GPU-resident `CUDAGraph`/`torch.compile` execution.
  3. Full causal component ablations, Polar Express step ($K \in \{1,2,3,5\}$) speed–stability frontier, and orbit-average-safe mechanistic verification.

---

## Explaining the Science: Layman, Plain & Expert Guides

### Layman Explanation (More Detail)
Imagine teaching a student modular addition by showing them 30% of the addition table for a 113-hour clock. A standard optimizer like AdamW lets the student quickly scribble a huge, messy cheat sheet (memorization) with giant weights. Only very slowly does a gentle penalty ("weight decay") erase the cheat sheet so the student notices the underlying circle pattern. Worse yet, once the student gets confident, tiny 32-bit computer rounding errors in the final scoring layer ("Softmax Collapse") can accidentally corrupt their answers and make them suddenly forget what they just learned.

Our approach fixes every piece of this bottleneck at once: (1) we cap how big each neuron's cheat-sheet weights can get from step 1 so memorization shortcuts can't explode; (2) we use smart matrix-level updates (Polar Express and lazy curvature scaling) that move along *every* learning direction equally fast instead of getting stuck on the loudest memorization direction; (3) we fix the 32-bit rounding bug in the scoring function (`log1p`-CE) so once the model understands the clock rule, it never forgets it; and (4) we keep all numbers permanently on the GPU with fused execution so every training step takes fractions of a millisecond.

### Plain Technical Explanation
We evaluate fixed-architecture toy Transformers on $(a+b)\bmod 113$ (1-layer ReLU, no LayerNorm, 30% train, full-batch; [Nanda et al., 2023](https://arxiv.org/abs/2301.05217)) and $(a+b)\bmod 97$ (2-layer Pre-LN GELU, 50% & 30% train; [Power et al., 2022](https://arxiv.org/abs/2201.02177)). Rather than comparing against an untuned baseline, every optimizer undergoes independent learning-rate and regularization ("Goldilocks zone") screening on 3 dedicated seeds `{101, 102, 103}` before paired 20-seed confirmation (`{0..19}`). We track both **sustained generalization step** ($T_{\text{sustained}}^{99}$, ensuring accuracy stays $\ge 99\%$ for $H_{\min}=10{,}000$ post-crossing steps with zero truncation loophole) and **CUDA-synchronized GPU seconds** ($W_{\text{sustained}}^{99}$), alongside non-commutative $S_5$ permutation composition and modular division controls to verify generality.

### Expert Mathematical Formulation
For each 2D hidden matrix $W \in \mathbb{R}^{m \times n}$, **Candidate A** applies Tong Che's matched curvature-weighted spectral oracle (**Go-MUON**, [arXiv:2608.09763](https://arxiv.org/abs/2608.09763) Eqs. 17–35) with lazy $K=4$ `float64` trace-normalized OAS-shrunk Kronecker factors $P_A = \mathrm{OAS}(\widehat{A}_t)^{-1/4}$ (sample-and-hold, no EMA) and $P_B = \bar{B}_t^{-1/4}$ (backward EMA $\beta_B = 0.97$):
$$C_t = P_B \widehat{M}_t P_A, \qquad D_{0,t} = P_B \,\operatorname{PolarExpress}_K(C_t)\, P_A, \qquad D_t = \sqrt{\max\!\left(1, \frac{m}{n}\right)} \cdot \frac{\sqrt{\min(m, n)}}{\|D_{0,t}\|_F} D_{0,t}$$
replacing exact SVD with 5-step minimax polynomial **Polar Express** ([Amsel et al., 2025](https://arxiv.org/abs/2505.16932)), pairing the update with post-step per-row $\ell_2$ ball projection $\mathbf{w}_i \leftarrow \mathbf{w}_i \min(1, c/\|\mathbf{w}_i\|_2)$ (`init_norm=None` in Track 1A so $W_0$ is identical across all methods; [Volchkov & Rivlin, 2026](https://github.com/NiftyliuS/cliptogrok)) and Barron et al.'s ([arXiv:2610.31642](https://arxiv.org/abs/2610.31642)) cancellation-resistant cross-entropy $\mathcal{L} = \operatorname{softplus}(\operatorname{logsumexp}_{j \neq y}(z_j - z_y))$ (generalizing [Janati et al., 2026](https://arxiv.org/abs/2608.07436)) to enforce exact $\mathbf{1}^\top \nabla_z \mathcal{L} = 0$ near interpolation. **Candidate B** tests curvature-free spectral matrix-sign optimizers (`Muon`, `NorMuon`, `MuonHyperball`, `AngularMuown`, unscaled `C-Muon` from [`NVIDIA-NeMo/Emerging-Optimizers`](https://github.com/NVIDIA-NeMo/Emerging-Optimizers)) with the same `init_norm=None` per-row clipping and accurate cross-entropy.

---

## Glossary of Key Terms (Layman + Expert)

| Term | Layman Explanation | Expert Definition |
| :--- | :--- | :--- |
| **Grokking** | Suddenly generalizing to unseen test problems long after memorizing the training set. | Delayed generalization phase transition where validation accuracy jumps from near-chance to $\approx 100\%$ orders of magnitude after training loss approaches zero ([Power et al., 2022](https://arxiv.org/abs/2201.02177)). |
| **Sustained Grokking ($T_{\text{sustained}}^{99}$)** | The step where the model truly masters the task and never forgets it afterward. | Earliest step $t \le \text{search\_budget}$ with held-out accuracy $\ge 99\%$ that stays $\ge 99\%$ at every evaluation across $[t, t + H_{\min}]$ ($H_{\min} = 10{,}000$ confirmatory, zero truncation loophole; [Wang, 2026](https://arxiv.org/abs/2607.20512)). |
| **Softmax Collapse (SC)** | A 32-bit rounding bug where extreme confidence causes gradients to vanish or corrupt updates. | Floating-point absorption in `float32` $\log\sum_j e^{z_j}$ once margin $m \gtrsim 15.4$, violating $\mathbf{1}^\top \nabla_z \mathcal{L}=0$ and triggering post-grok readout collapse ([Prieto et al., 2025](https://arxiv.org/abs/2501.04697); [Janati et al., 2026](https://arxiv.org/abs/2608.07436)). |
| **Polar Orthogonalization (`Muon` / `Polar Express`)** | Balancing the matrix update so subtle generalizing directions learn as fast as loud memorizing directions. | Replacing momentum matrix $M = U\Sigma V^\top$ with its polar factor $UV^\top$ via GPU matmul minimax polynomials ([Amsel et al., 2025](https://arxiv.org/abs/2505.16932)). |
| **GO-MUON** | A curvature-aware version of Muon that scales input/output geometry before balancing directions. | Matched spectral oracle $D_0 = P_B \operatorname{Polar}(P_B \widehat{M} P_A) P_A$ using lazy $K=4$ OAS-shrunk Kronecker K-FAC inverse fourth roots and Frobenius grafting ([Che, 2026](https://arxiv.org/abs/2608.09763)). |
| **Per-Row $\ell_2$ Weight Norm Clipping** | Capping each neuron's weight length every step so oversized memorization tables cannot form. | Post-step Euclidean ball projection $\mathbf{w}_{\text{row}} \leftarrow \mathbf{w}_{\text{row}}\min(1, c/\|\mathbf{w}_{\text{row}}\|_2)$ eliminating weight decay schedules ([Volchkov & Rivlin, 2026](https://github.com/NiftyliuS/cliptogrok)). |
| **Naïve Loss Minimization (NLM) & $\perp$Grad** | Pushing confidence higher just by stretching existing weights instead of learning better rules; $\perp$Grad removes that stretch. | Radial gradient component parallel to weights $\frac{\langle g,w\rangle}{\|w\|^2}w$; $\perp$Grad projects gradients orthogonal to $w$ ([Prieto et al., 2025](https://arxiv.org/abs/2501.04697)). |
| **Orbit-Safe 2D DFT `(k,k)` Power Share & `K_95`** | Measuring how much of the model's answer comes from pure circular addition waves rather than memorization, even when the model spreads its answer across many frequencies. | Fraction of non-DC 2D Fourier logit power on the task-aligned `(k,k)` diagonal plus adaptive `K_95` and prefix restricted/excluded loss at `K ∈ {5, 10, 20}` ([Nanda et al., 2023](https://arxiv.org/abs/2301.05217); [Janati et al., 2026](https://arxiv.org/abs/2608.07436)). |

---

## Results & Visualizations (Auto-Generated from `results/`)

![Stage 2 Baselines & Controls Comparison](assets/stage2_baselines_comparison.png)

![Stage 1 Pilot Diagnostics](assets/stage1_pilot_diagnostics.png)

### Official Experimental Runs Table

<!-- AUTO:ALL_RUNS_TABLE:START -->
| Run ID | Stage | Track | Task | Method | Seed | T_tr99 | T_s95 | T_f99 | T_s99 | W_s95 / W_s99 | Collapses | Min Post-99 | Final Test | ms/step |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1-01_candA_go_muon_pe5_rowclip_s101` | `stage1` | `1A` | mod_add_nanda (p=113, 30%) | Candidate A: Go-MUON (PolarExp-5, K=4) + RowClip (c=4.0) + log1p-CE | `101` | 40 | 610 | 1,460 | DNF | 30.97s / DNF | 0 | 98.60% | 99.47% | 48.48 |
| `S2-01_ctrl_random_label_candA_s101` | `stage2` | `control` | random_label_nanda (p=113, 30%) | Control: Random-Label Anti-Leakage (Candidate A) | `101` | 40 | DNF | DNF | DNF | DNF / DNF | 0 | — | 1.09% | 49.59 |
| `S2-02_adamw_lr1e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101` | 280 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.35% | 11.33 |
| `S2-02_adamw_lr1e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=1e-3, wd=3.0) + log1p-CE | `101` | 310 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.35% | 11.07 |
| `S2-02_adamw_lr3e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=3e-3, wd=3.0) + log1p-CE | `101` | 180 | 3,100 | 3,100 | 3,100 | 34.53s / 34.53s | 0 | 99.66% | 100.00% | 12.33 |
| `S2-02_adamw_lr3e-3_wd5.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW (lr=3e-3, wd=5.0) + log1p-CE | `101` | 570 | DNF | 1,840 | DNF | DNF / DNF | 92 | 69.57% | 99.97% | 12.93 |
| `S2-02_adamw_rowclip_c4.0_lr3e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW + RowClip (c=4.0, init=None) + log1p-CE | `101` | 120 | DNF | DNF | DNF | DNF / DNF | 0 | — | 100.00% | 11.72 |
| `S2-02_adamw_rowclip_c4.0_lr3e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0, init=None) + log1p-CE | `101` | 180 | 2,450 | 2,450 | 2,450 | 27.91s / 27.91s | 0 | 99.52% | 100.00% | 12.33 |
| `S2-02_egd_rsvd36_lr1e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | EGD-RSVD (r=36) + AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101` | 210 | DNF | DNF | DNF | DNF / DNF | 0 | — | 1.32% | 57.41 |
| `S2-02_go_muon_pe5_noclip_lr0.08_wd0.25_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Go-MUON (PolarExp-5, K=4, no-clip) + log1p-CE | `101` | 40 | 560 | 630 | DNF | 29.22s / DNF | 0 | 97.04% | 98.81% | 50.17 |
| `S2-02_go_muon_svd_noclip_lr0.08_wd0.25_log1p_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Go-MUON (Exact SVD, K=4, no-clip) + log1p-CE | `101` | 40 | 480 | 540 | DNF | 41.71s / DNF | 0 | 98.34% | 99.42% | 83.84 |
| `S2-02_go_muon_svd_noclip_lr0.08_wd0.25_stockce_s101` | `stage2` | `control` | mod_add_nanda (p=113, 30%) | Control: Go-MUON (Exact SVD, K=4, no-clip) + stock fp32 CE | `101` | 40 | 440 | 510 | 510 | 38.93s / 45.30s | 0 | 99.09% | 99.68% | 81.28 |
| `S2-02_gradnorm_adamw_lr1e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | GradNorm + AdamW (lr=1e-3, wd=1.0) + log1p-CE | `101` | 330 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.44% | 11.66 |
| `S2-02_gradnorm_adamw_lr3e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | GradNorm + AdamW (lr=3e-3, wd=3.0) + log1p-CE | `101` | 200 | 6,100 | 6,200 | 6,200 | 76.15s / 77.40s | 0 | 99.62% | 100.00% | 13.33 |
| `S2-02_grokfast_ema_lr1e-3_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Grokfast-EMA (a=0.98, l=2.0) + AdamW (wd=1.0) + log1p-CE | `101` | 1,470 | DNF | DNF | DNF | DNF / DNF | 0 | — | 1.12% | 11.43 |
| `S2-02_grokfast_ema_lr3e-3_wd3.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Grokfast-EMA (a=0.98, l=2.0) + AdamW (lr=3e-3, wd=3.0) + log1p-CE | `101` | 620 | DNF | DNF | DNF | DNF / DNF | 0 | — | 2.96% | 11.94 |
| `S2-02_lean5_lr0.04_wd0.2_alr4e-3_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Lean5 (unit scale, lr=0.04, wd=0.2) + log1p-CE | `101` | 70 | 2,800 | 3,000 | 3,000 | 70.05s / 74.88s | 0 | 99.38% | 100.00% | 24.78 |
| `S2-02_lion_noclip_lr3e-4_wd1.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Lion (no-clip, lr=3e-4, wd=1.0) + log1p-CE | `101` | 820 | DNF | DNF | DNF | DNF / DNF | 0 | — | 96.03% | 12.10 |
| `S2-02_lion_rowclip_c2.0_lr1e-3_wd0.0_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Lion + RowClip (c=2.0, init=None) + log1p-CE | `101` | 250 | DNF | 8,000 | DNF | DNF / DNF | 130 | 7.45% | 99.24% | 13.48 |
| `S2-02_lion_rowclip_c4.0_lr1e-3_wd0.1_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Lion + RowClip (c=4.0, lr=1e-3, wd=0.1, init=None) + log1p-CE | `101` | 250 | DNF | DNF | DNF | DNF / DNF | 0 | — | 99.02% | 12.54 |
| `S2-02_muon_ns5_lr0.02_wd0.1_alr1e-3_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Muon (NS-5, lr=0.02, wd=0.1, aux=1e-3) + log1p-CE | `101` | 90 | 6,300 | 6,600 | 6,600 | 155.98s / 163.30s | 0 | 99.07% | 100.00% | 24.87 |
| `S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_fp64ce_s101` | `stage2` | `control` | mod_add_nanda (p=113, 30%) | Control: Muon (PolarExp-5) + exact fp64-CE | `101` | 50 | 1,870 | 2,050 | 2,050 | 49.28s / 53.87s | 0 | 99.46% | 100.00% | 25.90 |
| `S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | Muon (PolarExp-5, lr=0.04, wd=0.2, aux=4e-3) + log1p-CE | `101` | 50 | 2,100 | 2,200 | 2,200 | 56.88s / 59.59s | 0 | 99.02% | 100.00% | 26.26 |
| `S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_stockce_s101` | `stage2` | `control` | mod_add_nanda (p=113, 30%) | Control: Muon (PolarExp-5) + stock fp32 CE | `101` | 50 | DNF | 1,880 | DNF | DNF / DNF | 172 | 12.52% | 100.00% | 23.46 |
| `S2-02_orthograd_adamw_lr1e-2_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | OrthoGrad + AdamW (lr=1e-2, wd=0) + log1p-CE | `101` | 110 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.91% | 14.50 |
| `S2-02_orthograd_adamw_lr3e-3_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | OrthoGrad + AdamW (lr=3e-3, wd=0) + log1p-CE | `101` | 210 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.23% | 13.92 |
| `S2-02_orthograd_sgd_lr3e-2_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | OrthoGrad + SGD (lr=3e-2, wd=0) + log1p-CE | `101` | DNF | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.79% | 13.63 |
| `S2-02_soap_lr3e-3_wd0.5_s101` | `stage2` | `1A` | mod_add_nanda (p=113, 30%) | SOAP (lr=3e-3, wd=0.5) + log1p-CE | `101` | 60 | 5,550 | 5,700 | 5,700 | 356.92s / 365.96s | 0 | 99.43% | 100.00% | 61.51 |
| `S2-03_stablemax_adamw_lr3e-3_wd0_s101` | `stage2` | `1B` | mod_add_nanda (p=113, 30%) | StableMax + AdamW (lr=3e-3, wd=0) | `101` | 440 | DNF | DNF | DNF | DNF / DNF | 0 | — | 0.29% | 10.75 |
<!-- AUTO:ALL_RUNS_TABLE:END -->

### Concrete Side-by-Side Held-Out Predictions vs. Ground Truth (`Candidate A` vs. `Muon PE5` vs. `Random-Label Control`)

<!-- AUTO:STAGE1_SAMPLES:START -->
| Input Prompt | Ground Truth | Candidate A (`Go-MUON+Clip`) | Baseline (`Muon PE5 + log1p-CE`) | Control (`Random-Label`) |
| :--- | :---: | :---: | :---: | :---: |
| `41 + 81 (mod 113) = 9` | `9` | `9` (`1.000`, OK) | `9` (`1.000`, OK) | `67` (`0.845`, MISS) |
| `16 + 33 (mod 113) = 49` | `49` | `49` (`1.000`, OK) | `49` (`1.000`, OK) | `95` (`0.563`, MISS) |
| `94 + 13 (mod 113) = 107` | `107` | `107` (`1.000`, OK) | `107` (`1.000`, OK) | `1` (`0.808`, MISS) |
| `39 + 21 (mod 113) = 60` | `60` | `60` (`1.000`, OK) | `60` (`1.000`, OK) | `62` (`0.414`, MISS) |
| `45 + 18 (mod 113) = 63` | `63` | `63` (`1.000`, OK) | `63` (`1.000`, OK) | `91` (`0.902`, MISS) |
<!-- AUTO:STAGE1_SAMPLES:END -->

- **Hugging Face Model Collection Checkpoints:** [`S1-01 Candidate A`](https://huggingface.co/BurnyCoder/fastgrok-s1-01-candA-go-muon-nanda1l-p113), [`S2 Muon PE5`](https://huggingface.co/BurnyCoder/fastgrok-s2-muon-pe5-nanda1l-p113), [`S2 SOAP`](https://huggingface.co/BurnyCoder/fastgrok-s2-soap-nanda1l-p113), [`S2 Go-MUON no-clip`](https://huggingface.co/BurnyCoder/fastgrok-s2-go-muon-noclip-nanda1l-p113), [`S2 Lion+RowClip`](https://huggingface.co/BurnyCoder/fastgrok-s2-lion-rowclip-nanda1l-p113)
- **Full Visualizations (X/Twitter Summary, NeurIPS Poster, Animated Grokking Race, Live Dashboard Screenshot, GitHub Pages UI):** *Will be auto-generated once Stages 2–6 confirm all baselines, ablations, and 20-seed comparisons.*

---

## Run Matrix & Progress

Full live run matrix and hardware telemetry are maintained in [`reports/runs.md`](reports/runs.md) and [`reports/progress.md`](reports/progress.md):
- **Completed:** Stage 0 literature/SoTA/methods reviews ([`reports/literature-review.md`](reports/literature-review.md), [`reports/state-of-the-art-review.md`](reports/state-of-the-art-review.md), [`reports/standardized-methods-review.md`](reports/standardized-methods-review.md)), pre-registration ([`reports/preregistration.md`](reports/preregistration.md), Rev. 3 symmetric grid amendment), Independent Adversarial Reviews #1–#4 ([`reports/reviews/`](reports/reviews/)), core package `src/fastgrok/` with 28/28 passing pytest tests, Stage 1 pilot (`S1-01`), and Stage 2 baselines & controls (`28` runs, 5 checkpoints uploaded to Hugging Face Collection).
- **Planned:** Stages 3–7 spanning Candidate B selection & Track 1B, Power 2L $p=97$ (50% & 30%), $S_5$ & modular-division negative controls, causal ablations, Polar Express step–stability frontier, GPU wall-clock `CUDAGraph` ablations, and **20-seed paired confirmations** (`seeds 0..19`, strictly disjoint from screening seeds `{101..105}`) on a local NVIDIA RTX 5070 8 GB (PyTorch `2.11.0+cu128`, CUDA 13.4 driver, TF32 disabled, \$0 cloud cost).

---

## Repository Structure, Features & Technologies

- **Technologies:** Python 3.12 (`uv`), PyTorch CUDA 12.8 (`torch.cuda.CUDAGraph`, `SDPA`), [`NVIDIA-NeMo/Emerging-Optimizers`](https://github.com/NVIDIA-NeMo/Emerging-Optimizers), [`lion-pytorch`](https://github.com/lucidrains/lion-pytorch), SciPy/NumPy, Matplotlib/Plotly, FastAPI live dashboard, GitHub Pages static explorer, Hugging Face Hub Collection, LaTeX (`pdflatex`).
- **Key Reports & Docs:**
  - [`reports/literature-review.md`](reports/literature-review.md) — Full-text review of 23 papers (2022–2026)
  - [`reports/state-of-the-art-review.md`](reports/state-of-the-art-review.md) — Verified published SoTA leaderboard & reusable libraries
  - [`reports/standardized-methods-review.md`](reports/standardized-methods-review.md) — Canonical benchmarks, controls, metrics & statistical protocol
  - [`reports/preregistration.md`](reports/preregistration.md) — Pre-specified hypotheses ($H_1$–$H_6$) & falsification criteria
  - [`reports/runs.md`](reports/runs.md) & [`reports/progress.md`](reports/progress.md) — Live run matrix & hardware telemetry
  - [`reports/reviews/`](reports/reviews/) — Independent NeurIPS-style adversarial self-reviews at every stage

---

## Installation & Reproducibility

```bash
# 1. Clone repository
git clone https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer.git
cd faster-grokking-of-modular-addition-in-toy-transformer

# 2. Copy local config template
cp .env.example .env

# 3. Create local uv virtual environment and install dependencies (CUDA 12.8+)
uv venv --python 3.12 .venv
uv sync

# 4. Run full TDD verification suite (28/28 passing)
uv run pytest -v

# 5. Regenerate all tables, figures, UI JSON, and LaTeX macros from results/
uv run python scripts/regenerate_all.py
```

---

## To-Do / Next Steps

- [x] Full-text literature, SoTA, and standardized-methods reviews (23 papers + 9 repos)
- [x] Pre-registration pushed to GitHub before any results exist (Rev. 2 + symmetric Rev. 3 grid amendment)
- [x] Independent Adversarial Review #1 (preregistration & methodology audit — all 7 critical & 11 minor issues resolved)
- [x] Modular core package (`src/fastgrok/`), vendored upstream helpers, live dashboard, and 28-test TDD suite (`tests/`)
- [x] Independent Adversarial Review #2 (code, math, systems & security audit — all 10 critical bugs resolved)
- [x] Stage 1 Candidate A pilot (`S1-01`, HF upload, automated regeneration) + Independent Adversarial Review #3
- [x] Stage 2 fast Track 1A/1B baselines & controls (`28` runs, 4 HF uploads) + Independent Adversarial Review #4
- [ ] Stages 3–6 GPU experiments + Hugging Face Collection uploads + per-stage reviews
- [ ] Automated regeneration (`scripts/regenerate_all.py`), diagrams, `reports/paper.pdf`, GitHub Pages UI, and Final Independent Audit
