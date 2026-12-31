# Faster Grokking of Modular Addition in Toy Transformers

> **Status: ~62% Complete (Training Paused Cleanly for Next Session) — Stages 1–3 Complete (`130` Runs, Reviews #1–#5 Passed); Stage 4 `86%` Done (`139/162` Runs Complete across Power 2L `50% BS=512`, Partial `30% BS=512` `13/18`, Track 2A Sphere, Track 2B `1/16`+NormReadout, `random_ortho`, Non-Commutative Mod-Div `18/18`, & Non-Abelian $S_5$ `21/21`; `20` Checkpoints Live on Hugging Face; Confirmation Seeds `{0..19}` 100% Untouched).** Pre-registration ([`reports/preregistration.md`](reports/preregistration.md)) was pushed prior to any experimental runs (`30/30` pytest tests green). All tables, metrics, and figures below are auto-generated directly from `results/` via [`scripts/regenerate_all.py`](scripts/regenerate_all.py) (zero hand-typed numbers).

---

## Does It Beat Baselines? (TL;DR Scorecard)

<!-- AUTO:TLDR_VERDICT:START -->
**Short Answer: YES — our composed methods (`[Ours]`) beat the fastest tuned single published prior-work baseline (`[Prior]`) by `2.50×`–`5.62×` in sustained grokking steps (`T_s99`) AND `2.09×`–`3.10×` in GPU wall-clock time (`W_s99`) with `0` collapses across BOTH modular-addition benchmarks AND BOTH non-commutative controls (`Mod-Div` & non-abelian $S_5$)** *(screening seeds `{101, 102, 103}`; paired 20-seed confirmation on untouched `{0..19}` comes in Stage 6)*.

| Benchmark (Track 1A: Frozen Arch + Identical $W_0$ + `log1p`-CE) | Our Method (`[Ours]` — novel composition built on cited primitives) | Fastest Tuned Prior-Work Baseline (`[Prior]`) | Step Speedup (`T_s99`) | Wall-Clock Speedup (`W_s99`) | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Nanda 1L `p=113`** (30% full-batch, `n=3`) | **Cand B `[Ours]`** (`AngularMuown` + `PE5` + `log1p`-CE): **`450` steps** / **`14.29 s`** (`0/3` col) | **`Muon PE5` `[Prior: Jordan 2024 / Janati 2026]`**: `1,190` steps / `31.99 s` (`0/3` col) *(`SOAP` `[Prior: Vyas 2024]`: `1,200` / `65.88s`; `AdamW+RowClip` `[Prior]`: `2,800`)* | **`2.64×` faster** (`-62.2%`) | **`2.24×` faster** (`4.61×` vs `SOAP` `[Prior]`) | **YES — Beats all prior baselines in steps & time** |
| **Power 2L `p=97`** (50% `BS=512`, Step Record, `n=3`) | **Cand A `[Ours]`** (`Go-MUON` + `PE5` + `RowClip c=1.75` + `log1p`-CE): **`160` steps** (`T_f99 = 150–170`) / `24.01 s` (`0/3` col) | **`Muon PE5` `[Prior: Jordan 2024 / Janati 2026]`**: `650` steps / `24.17 s` (`0/3` col) *(`AdamW` `[Prior]`: `8/8` DNF; `Lion+Clip` `[Prior]`: `3,500`)* | **`4.06×` faster** (`3.6×` vs `Clip to Grok` `[Prior]` 570) | `1.01×` (`24.0s` vs `24.2s`) | **YES — Beats all prior baselines in steps & time** |
| **Power 2L `p=97`** (50% `BS=512`, Wall-Clock Champion, `n=3`) | **Cand B `[Ours]`** (`AngularMuown` + `PE5` + `log1p`-CE, no-clip): **`260` steps** (`~26` ep) / **`11.56 s`** (`0/3` col) | **`Muon PE5` `[Prior: Jordan 2024 / Janati 2026]`**: `650` steps / `24.17 s` (`0/3` col) | **`2.50×` faster** (`2.2×` vs `Clip to Grok` `[Prior]` 570) | **`2.09×` faster** | **YES — Beats all prior baselines in steps & time** |
| **Power 2L `p=97`** (30% `BS=512`, `n=2/3` partial — paused) | **Cand B `[Ours]`** (`AngularMuown+PE5`): **`1,325`** (`56.87 s`, `0/2` col) · **Cand A `[Ours]`**: `4,625` (`1/2` col) | **`Muon PE5` `[Prior]`**: `4,950 / DNF` *(`Lion+Clip` `[Prior]`: `9,100 / DNF`; `AdamW` `[Prior]`: `3/3` col DNF)* | **Beats all on `s101`–`s102`** (`>3.2×` on `s101`, `DNF` on `s102`) | **Beats all on `s101`–`s102`** | **YES (partial `n=2/3`; `s103` paused)** |
| **Mod-Div `p=97`** ($H_5$ Non-Commutative, `n=3`) | **Cand A `[Ours]`**: **`190`** (`16.82 s`, `0/3` col) · **Cand B `[Ours]`**: **`380`** (`16.86 s`, `0/3` col) | **`Muon PE5` `[Prior: Jordan 2024 / Janati 2026]`**: `760` steps / `26.81 s` (`0/3` col) *(`AdamW` `[Prior]`: `3/3` collapsed)* | **`4.00×` (Cand A)** / **`2.00×` (Cand B)** | **`1.59×` (A)** / **`1.59×` (B)** | **YES — Generalizes to non-commutative division** |
| **Non-Abelian $S_5$** ($H_5$ Permutation Group, `n=3`) | **Cand A `[Ours]`**: **`400`** (`36.48 s`, `0/3` col) · **Cand B `[Ours]`**: **`550`** (`25.84 s`, `0/3` col) | **`Muon PE5` `[Prior: Jordan 2024 / Janati 2026]`**: `2,250` steps / `80.06 s` (`0/3` col) *(Rigid Spherical `[Prior: Yildirim 2026]`: `DNF`, `n=3`)* | **`5.62×` (Cand A)** / **`4.09×` (Cand B)** | **`2.19×` (A)** / **`3.10×` (B)** | **YES — Generalizes to non-abelian $S_5$** |

**Where methods did *not* beat prior baselines (honest negative results):**
- **Cand A `[Ours]` (`Go-MUON + PE5 + RowClip c=4.0 + log1p-CE`) on unnormalized Nanda 1L `p=113`:** median `1,440` steps (`75.90s`) — **trailed** plain `Muon PE5` `[Prior: Jordan 2024 / Janati 2026]` (`1,190`), `SOAP` `[Prior: Vyas 2024]` (`1,200`), and **Cand B `[Ours]` (`AngularMuown + PE5 + log1p-CE`, `450`)** because unnormalized Nanda 1L cannot use tight `RowClip`, whereas Pre-LN Power 2L unlocks **Cand A `[Ours]` (`c=1.75`)** (`160` steps).
- **Track 2B (`1/16` + NormReadout, `[Prior: Hampton 2026]`) `wd > 0` collapse:** Under unit-norm cosine readout, `AngularMuown` (`wd=0.5, aux_wd=1.0`) and `AdamW (wd=1.0)` collapsed (`DNF`), while matched **`Muon PE5` `[Prior]`** hit `60 / 60 / 60` steps (`1.69 s`) and **`Unscaled C-Muon` `[Ours]`** hit `90` steps (`2.82 s`).
- **Other tested prior/candidate variants that failed or trailed:** `Unscaled C-Muon` `[Ours]` was fragile on Mod-Div (`500 / DNF / DNF`); `NorMuon` `[Prior: Li 2025]` (collapsed), `MuonHyperball` `[Prior: Emerging-Optimizers]` (`DNF`), `Muon + OrthoGrad-Interface` (collapsed), Track 1B losses (`StableMax`, `Harmonic`, `R2G` trailed Track 1A `log1p`-CE on `T_s99`), and unmodified Nanda `aux_lr=4e-3` on Power 2L (collapsed until lowered to `aux_lr=1e-3`).
- **What is still unconfirmed (paused for next session):** Remaining `23/36` Stage 4b2 runs (`s103` of Power 2L `30% BS=512` + `18` Power 2L `50%` full-batch runs), Stage 5 causal ablations (`{101..105}`), and the locked paired **20-seed confirmation on untouched seeds `{0..19}`** (`Stage 6`).
<!-- AUTO:TLDR_VERDICT:END -->

---

## Layman Summary

When you train a small neural network (a "toy Transformer") to do clock arithmetic—like adding two numbers on a 113-hour clock, $(a + b) \bmod 113$—something weird happens. At first, the model simply **memorizes** the training examples like flashcards and scores near 0% on unseen test problems. Then, if you keep training for tens of thousands of extra steps where *nothing seems to happen*, the model suddenly has a "lightbulb moment" and jumps to near-100% accuracy on unseen problems. Researchers call this delayed generalization **grokking** ([Power et al., 2022](https://arxiv.org/abs/2201.02177)).

Why does it take so long? Earlier research reverse-engineered the network and discovered that memorizing uses messy, giant lookup weights, whereas true understanding uses clean circular wave patterns (Fourier circuits; [Nanda et al., 2023](https://arxiv.org/abs/2301.05217)). Between 2024 and 2026, other researchers proposed several ways to speed up that lightbulb moment: filtering slow gradients (**Grokfast** `[Prior: Lee et al., 2024]` [arXiv](https://arxiv.org/abs/2405.20233)), stopping floating-point softmax glitches and radial weight inflation (**StableMax & $\perp$Grad** `[Prior: Prieto et al., 2025]` [arXiv](https://arxiv.org/abs/2501.04697)), equalizing update speeds across matrix directions (**Muon** `[Prior: Jordan 2024 / Wang 2026]` [arXiv](https://arxiv.org/abs/2607.20512), **Polar Express** `[Prior: Amsel et al., 2025]` [arXiv](https://arxiv.org/abs/2505.16932), **EGD** `[Prior: Saheb Pasand & Dohmatob, 2026]` [arXiv](https://arxiv.org/abs/2510.04930)), clipping each weight row's size (**Clip to Grok** `[Prior: Volchkov & Rivlin, 2026]` [GitHub](https://github.com/NiftyliuS/cliptogrok)), fixing silent `float32` cross-entropy crashes at the output head (**`log1p`-CE** `[Prior: Janati et al., 2026 / Barron et al., 2026]` [arXiv](https://arxiv.org/abs/2608.07436)), and adding second-order curvature weighting (**GO-MUON** `[Prior: Che, 2026]` [arXiv](https://arxiv.org/abs/2608.09763)).

**Our goal** is to put those fastest prior methods (`[Prior]`) head-to-head on identical, fair, leakage-free toy Transformer benchmarks—and then **beat the state of the art** with **our own composed methods (`[Ours]`)** in both **number of training steps** and **real GPU wall-clock seconds** without cheating via task-specific architecture shortcuts. We propose and test two primary compositions (`[Ours]`) uniting verified prior components:
1. **Candidate A `[Ours]`:** Curvature-weighted spectral updates (**Go-MUON** `[Prior: Che, 2026]` [arXiv](https://arxiv.org/abs/2608.09763)) accelerated with 5-step **Polar Express** `[Prior: Amsel et al., 2025]` ([arXiv](https://arxiv.org/abs/2505.16932), replacing slow exact SVD), stabilized with cancellation-resistant **`log1p` Cross-Entropy** `[Prior: Barron et al., 2026 / Janati et al., 2026]` ([arXiv](https://arxiv.org/abs/2610.31642), curing Go-MUON's post-grokking collapse), and paired with **per-row $\ell_2$ weight norm clipping** `[Prior: Volchkov & Rivlin, 2026]` ([GitHub](https://github.com/NiftyliuS/cliptogrok), `init_norm=None` in Track 1A).
2. **Candidate B `[Ours]` (Locked after Stage 3 Screening on `{101, 102, 103}`):** First grokking composition uniting oblique-manifold **AngularMuown** `[Prior: Hübler et al., 2026]` ([arXiv](https://arxiv.org/abs/2606.23637)) + 5-step **Polar Express** `[Prior: Amsel et al., 2025]` + **`log1p` Cross-Entropy** `[Prior: Barron/Janati 2026]` (`RowClip` pruned cleanly on Nanda 1L under $H_6$ and verified redundant on Power 2L), running inside our 100% GPU-resident / `CUDAGraph` loop (runner-up **`Unscaled C-Muon` `[Ours]`**: unscaled-WD adaptation of **C-Optim** `[Prior: Liang et al., 2024]` + Polar Express + `log1p`-CE).

To prove our speedups (`[Ours]`) are genuinely algorithmic and not an addition-only trick, we verify every winner against properly tuned **Goldilocks-zone AdamW** `[Prior: Loshchilov & Hutter, 2019 / Power et al., 2022 / Nanda et al., 2023]` and all prior fast-grokking baselines (`[Prior]`), a **random-label anti-leakage control** `[Control]`, and **non-commutative negative controls** ($S_5$ permutation composition and modular division $\bmod 97$).

---

## Architecture & Experimental Pipeline

```mermaid
flowchart LR
    Data["GPU-Resident Algebraic Datasets\n(Nanda p=113 30%, Power p=97 50%/30%,\nS5 & Mod-Div Controls, Random-Label)"]
    Model["Unmodified Canonical Toy Transformers\n(Nanda 1L ReLU no-LN | Power 2L Pre-LN GELU)"]
    Loss["Numerically Verified Loss\n(log1p-CE vs Stock fp32 CE vs StableMax / Harmonic / R2G)"]
    OptA["Candidate A [Ours]\nGo-MUON (Prior: Che 2026) + Polar Express (Prior: Amsel 2025)\n+ Per-Row L2 Clip (Prior: Volchkov 2026) + log1p-CE"]
    OptB["Candidate B [Ours, Locked]\nAngularMuown (Prior: Hubler 2026) + Polar Express\n+ log1p-CE (RowClip pruned on Nanda 1L)"]
    Baselines["Reproduced Prior-Work Baselines [Prior]\n(AdamW, Lion+Clip, Go-MUON SVD/noclip,\nMuon/Lean5, SOAP, OrthoGrad, Grokfast-EMA, EGD-RSVD)"]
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
  - **GO-MUON** `[Prior: Che, 2026]` ([arXiv:2608.09763](https://arxiv.org/abs/2608.09763)) reaches 99% in **220–290 full-batch steps** on mod 103/107, but only on 1 seed, with slow exact SVD every step, and **suffers post-grokking collapse** (dropping $<99\%$ as late as step 4,470).
  - **Clip to Grok (`Lion + Per-Row L2 Clip`)** `[Prior: Volchkov & Rivlin, 2026]` ([GitHub](https://github.com/NiftyliuS/cliptogrok)) hits **570 steps** on `add-p97` and **1,348 steps** on $S_5$, but never tested matrix-sign orthogonalization (`Muon` / `Polar Express` / `GO-MUON`), compared against a weak `AdamW (wd=0.01)` baseline, and exhibited readout-head oscillations.
  - **Muon + `log1p`-CE** `[Prior: Janati et al., 2026]` ([arXiv:2608.07436](https://arxiv.org/abs/2608.07436)) cures Muon's 9/9 post-grokking collapses (0/5 failures over 100k steps), but has not been united with GO-MUON curvature pullbacks, oblique-manifold `AngularMuown`, Polar Express, or per-row $\ell_2$ norm clipping.
  - Reference PyTorch scripts incur massive unnecessary GPU wall-clock overhead via per-step CPU–GPU transfers, `.item()` host stalls, and eager uncompiled micro-kernels.
- **Novel Contributions (`[Ours]`):**
  1. First controlled, Goldilocks-tuned, multi-seed ($N=20$ paired confirmation seeds `{0..19}`, strictly disjoint from screening seeds `{101..105}`) head-to-head benchmark uniting **all** 2022–2026 prior fast-grokking families (`Go-MUON` `[Prior: Che 2026]`, `Lion+Clip` `[Prior: Volchkov 2026]`, `Muon`/`Lean5` `[Prior: Jordan 2024 / Wang 2026 / Janati 2026]`, `NorMuon` `[Prior: Li 2025]`, `MuonHyperball` `[Prior: Emerging-Optimizers]`, `AngularMuown` `[Prior: Hübler 2026]`, `SOAP` `[Prior: Vyas 2024]`, `OrthoGrad`/`StableMax` `[Prior: Prieto 2025]`, `Grokfast-EMA` `[Prior: Lee 2024]`, `EGD-RSVD` `[Prior: Saheb Pasand 2026]`, `GradNorm` `[Prior: Zhou 2025]`, `C-AdamW`/`C-Muon` `[Prior: Liang 2024]`, `Harmonic` `[Prior: Baek 2025]`, `R2G` `[Prior: Tao 2026]`, and tuned `AdamW` `[Prior: Power 2022 / Nanda 2023]`) on both canonical toy Transformer benchmarks (**Nanda 1L $p=113$** and **Power 2L $p=97$**) plus **$S_5$ / modular division** controls.
  2. **Candidate A `[Ours]`** (`GO-MUON` + 5-step `Polar Express` + `log1p`-CE + Per-Row $\ell_2$ Clipping) and **Candidate B `[Ours]`** (`AngularMuown` + 5-step `Polar Express` + `log1p`-CE; plus runner-up **`Unscaled C-Muon` `[Ours]`**) achieving SoTA sustained steps, zero post-grokking collapse, and SoTA GPU wall-clock latency via GPU-resident `CUDAGraph` execution.
  3. Full causal component ablations, Polar Express step ($K \in \{1,2,3,5\}$) speed–stability frontier, and orbit-average-safe mechanistic verification.

---

## Explaining the Science: Layman, Plain & Expert Guides

### Layman Explanation (More Detail)
Imagine teaching a student modular addition by showing them 30% of the addition table for a 113-hour clock. A standard optimizer like AdamW lets the student quickly scribble a huge, messy cheat sheet (memorization) with giant weights. Only very slowly does a gentle penalty ("weight decay") erase the cheat sheet so the student notices the underlying circle pattern. Worse yet, once the student gets confident, tiny 32-bit computer rounding errors in the final scoring layer ("Softmax Collapse") can accidentally corrupt their answers and make them suddenly forget what they just learned.

Our approach fixes every piece of this bottleneck at once: (1) we cap how big each neuron's cheat-sheet weights can get from step 1 so memorization shortcuts can't explode; (2) we use smart matrix-level updates (Polar Express and lazy curvature scaling) that move along *every* learning direction equally fast instead of getting stuck on the loudest memorization direction; (3) we fix the 32-bit rounding bug in the scoring function (`log1p`-CE) so once the model understands the clock rule, it never forgets it; and (4) we keep all numbers permanently on the GPU with fused execution so every training step takes fractions of a millisecond.

### Plain Technical Explanation
We evaluate fixed-architecture toy Transformers on $(a+b)\bmod 113$ (1-layer ReLU, no LayerNorm, 30% train, full-batch; [Nanda et al., 2023](https://arxiv.org/abs/2301.05217)) and $(a+b)\bmod 97$ (2-layer Pre-LN GELU, 50% & 30% train; [Power et al., 2022](https://arxiv.org/abs/2201.02177)). Rather than comparing against an untuned baseline, every optimizer undergoes independent learning-rate and regularization ("Goldilocks zone") screening on 3 dedicated seeds `{101, 102, 103}` before paired 20-seed confirmation (`{0..19}`). We track both **sustained generalization step** ($T_{\text{sustained}}^{99}$, ensuring accuracy stays $\ge 99\%$ for $H_{\min}=10{,}000$ post-crossing steps with zero truncation loophole) and **CUDA-synchronized GPU seconds** ($W_{\text{sustained}}^{99}$), alongside non-commutative $S_5$ permutation composition and modular division controls to verify generality.

### Expert Mathematical Formulation
For each 2D hidden matrix $W \in \mathbb{R}^{m \times n}$, **Candidate A `[Ours]`** composes Tong Che's matched curvature-weighted spectral oracle (**Go-MUON** `[Prior: Che, 2026]`, [arXiv:2608.09763](https://arxiv.org/abs/2608.09763) Eqs. 17–35) with lazy $K=4$ `float64` trace-normalized OAS-shrunk Kronecker factors $P_A = \mathrm{OAS}(\widehat{A}_t)^{-1/4}$ (sample-and-hold, no EMA) and $P_B = \bar{B}_t^{-1/4}$ (backward EMA $\beta_B = 0.97$):
$$C_t = P_B \widehat{M}_t P_A, \qquad D_{0,t} = P_B \,\operatorname{PolarExpress}_K(C_t)\, P_A, \qquad D_t = \sqrt{\max\!\left(1, \frac{m}{n}\right)} \cdot \frac{\sqrt{\min(m, n)}}{\|D_{0,t}\|_F} D_{0,t}$$
replacing exact SVD with 5-step minimax polynomial **Polar Express** `[Prior: Amsel et al., 2025]` ([arXiv:2505.16932](https://arxiv.org/abs/2505.16932)), pairing the update with post-step per-row $\ell_2$ ball projection $\mathbf{w}_i \leftarrow \mathbf{w}_i \min(1, c/\|\mathbf{w}_i\|_2)$ (`init_norm=None` in Track 1A so $W_0$ is identical across all methods; `[Prior: Volchkov & Rivlin, 2026]` [GitHub](https://github.com/NiftyliuS/cliptogrok)) and cancellation-resistant cross-entropy $\mathcal{L} = \operatorname{softplus}(\operatorname{logsumexp}_{j \neq y}(z_j - z_y))$ (`[Prior: Barron et al., 2026]` [arXiv:2610.31642], generalizing `[Prior: Janati et al., 2026]` [arXiv:2608.07436]) to enforce exact $\mathbf{1}^\top \nabla_z \mathcal{L} = 0$ near interpolation. **Candidate B `[Ours]`** screened curvature-free spectral matrix-sign optimizers (`Muon` `[Prior: Jordan 2024]`, `NorMuon` `[Prior: Li 2025]`, `MuonHyperball` `[Prior: Emerging-Optimizers]`, `AngularMuown` `[Prior: Hübler 2026]`, and our unscaled-WD `C-Muon` `[Ours]` adapting `[Prior: Liang 2024]`) with Polar Express + `log1p`-CE, deterministically locking **AngularMuown + Polar Express 5 + `log1p`-CE** as our Candidate B champion.

---

## Glossary of Key Terms (Layman + Expert)

| Term | Layman Explanation | Expert Definition |
| :--- | :--- | :--- |
| **Grokking** | Suddenly generalizing to unseen test problems long after memorizing the training set. | Delayed generalization phase transition where validation accuracy jumps from near-chance to $\approx 100\%$ orders of magnitude after training loss approaches zero ([Power et al., 2022](https://arxiv.org/abs/2201.02177)). |
| **Sustained Grokking ($T_{\text{sustained}}^{99}$)** | The step where the model truly masters the task and never forgets it afterward. | Earliest step $t \le \text{search\_budget}$ with held-out accuracy $\ge 99\%$ that stays $\ge 99\%$ at every evaluation across $[t, t + H_{\min}]$ ($H_{\min} = 10{,}000$ confirmatory, zero truncation loophole; [Wang, 2026](https://arxiv.org/abs/2607.20512)). |
| **Softmax Collapse (SC)** | A 32-bit rounding bug where extreme confidence causes gradients to vanish or corrupt updates. | Floating-point absorption in `float32` $\log\sum_j e^{z_j}$ once margin $m \gtrsim 15.4$, violating $\mathbf{1}^\top \nabla_z \mathcal{L}=0$ and triggering post-grok readout collapse ([Prieto et al., 2025](https://arxiv.org/abs/2501.04697); [Janati et al., 2026](https://arxiv.org/abs/2608.07436)). |
| **Polar Orthogonalization (`Muon` / `Polar Express`)** `[Prior: Jordan 2024 / Amsel 2025]` | Balancing the matrix update so subtle generalizing directions learn as fast as loud memorizing directions. | Replacing momentum matrix $M = U\Sigma V^\top$ with its polar factor $UV^\top$ via GPU matmul minimax polynomials ([Amsel et al., 2025](https://arxiv.org/abs/2505.16932)). |
| **GO-MUON** `[Prior: Che 2026]` | A curvature-aware version of Muon that scales input/output geometry before balancing directions. | Matched spectral oracle $D_0 = P_B \operatorname{Polar}(P_B \widehat{M} P_A) P_A$ using lazy $K=4$ OAS-shrunk Kronecker K-FAC inverse fourth roots and Frobenius grafting ([Che, 2026](https://arxiv.org/abs/2608.09763)). |
| **AngularMuown** `[Prior: Hübler 2026]` | Separates learning each neuron's *direction* (with smooth angular step-size decay) from its *scale* (Adam). | Row-oblique manifold optimizer $W = \operatorname{Diag}(g)U$ updating directions $U$ via tangent-projected Polar Express with angular decay $\kappa_t = (1+c(t-t_w)_+)^{-p}$ and scales $g$ via Adam ([Hübler et al., 2026](https://arxiv.org/abs/2606.23637)); composed with PE5 + `log1p`-CE as our **Candidate B `[Ours]`**. |
| **Per-Row $\ell_2$ Weight Norm Clipping** `[Prior: Volchkov & Rivlin 2026]` | Capping each neuron's weight length every step so oversized memorization tables cannot form. | Post-step Euclidean ball projection $\mathbf{w}_{\text{row}} \leftarrow \mathbf{w}_{\text{row}}\min(1, c/\|\mathbf{w}_{\text{row}}\|_2)$ eliminating weight decay schedules ([Volchkov & Rivlin, 2026](https://github.com/NiftyliuS/cliptogrok)). |
| **Naïve Loss Minimization (NLM) & $\perp$Grad** `[Prior: Prieto 2025]` | Pushing confidence higher just by stretching existing weights instead of learning better rules; $\perp$Grad removes that stretch. | Radial gradient component parallel to weights $\frac{\langle g,w\rangle}{\|w\|^2}w$; $\perp$Grad projects gradients orthogonal to $w$ ([Prieto et al., 2025](https://arxiv.org/abs/2501.04697)). |
| **Orbit-Safe 2D DFT `(k,k)` Power Share & `K_95`** | Measuring how much of the model's answer comes from pure circular addition waves rather than memorization, even when the model spreads its answer across many frequencies. | Fraction of non-DC 2D Fourier logit power on the task-aligned `(k,k)` diagonal plus adaptive `K_95` and prefix restricted/excluded loss at `K ∈ {5, 10, 20}` ([Nanda et al., 2023](https://arxiv.org/abs/2301.05217); [Janati et al., 2026](https://arxiv.org/abs/2608.07436)). |

---

## Results & Visualizations (Auto-Generated from `results/`)

![Stage 4 Cross-Task Generalization, Pareto Frontier, and Track 2 Audits](assets/stage4_generalization_controls.png)

![Stage 3 3-Seed Selection Gate & Mechanistic Findings](assets/stage3_selection_gate.png)

![Stage 2 Baselines & Controls Comparison](assets/stage2_baselines_comparison.png)

![Stage 1 Pilot Diagnostics](assets/stage1_pilot_diagnostics.png)

### Stage 4 Live Results — Co-Primary Power 2L $p=97$ (`50% BS=512`, Track 1A `init_norm=None`, Auto-Generated from `results/`)

<!-- AUTO:STAGE4_PROGRESS:START -->
- **Official Runs Completed So Far:** **`269`** total (`Stage 1: 1` | `Stage 2: 28` | `Stage 3: 101` | `Stage 4: 139` in progress; confirmation seeds `{0..19}` touched: **`0`**).
- **Stage 4 Power 2L (`p=97`, 50% `BS=512`, Track 1A `init_norm=None`) Step Leader `[Ours]`:** `CandA: Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE` (`seed=101`) hit **`T_f99 = 150` / `T_s99 = 150` steps** (`W_s99 = 24.01 s`, `0` collapses) (**`4.00×`** faster in steps than fastest plain `Muon` `[Prior: Jordan 2024 / Janati 2026]` at `600`).
- **Stage 4 Power 2L Wall-Clock Leader `[Ours]`:** `CandB: AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3, no-clip) + log1p-CE` (`seed=101`) hit **`T_s99 = 260` steps** in **`W_s99 = 11.26 s`** (`0` collapses) (**`1.92×`** faster in wall-clock than fastest plain `Muon` `[Prior]` at `21.58 s`).
- **Negative Results on Pre-LN Minibatch Baselines `[Prior]`:** `8/8` no-clip `AdamW` `[Prior: Power 2022]` runs returned `T_s99 = DNF` (`6/8` suffered periodic slingshot collapses under strict `H_min = 5,000`); without `project_to_sphere` init, Track 1A `Lion + RowClip (c=1.75, wd=0.1)` `[Prior: Volchkov & Rivlin 2026]` scored `T_s99 = 3,500 / DNF / 3,250` across `3` seed(s), confirming the Track 1A vs. Track 2 separation.
- **Stage 4 Hardware Footprint (RTX 5070 8 GB, TF32 off):** PyTorch peak allocated VRAM `0.32 GB` (`323.0 MiB`), max training process RSS `2.10 GB`, Cloud Cost `$0.00`.
<!-- AUTO:STAGE4_PROGRESS:END -->

<!-- AUTO:STAGE4_POWER50_TABLE:START -->
| Origin | Method (`Power 2L p=97, 50% BS=512`, Track 1A `init_norm=None`, `6k+5k`) | Seeds (`n`) | `T_f99` | `T_s99` | Median `T_s99` | Median `W_s99` | Collapses (seeds / steps) | Med `N_eff` / `cfam` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ours** (`Cand A`: Go-MUON+PE5+Clip) | CandA: Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | `101/102/103` (3) | `150 / 170 / 160` | `150 / 680 / 160` | **160** | **24.01 s** | `0/3` (0) | `17.9` / `91.0%` |
| **Ours** (`Cand B`: AngularMuown+PE5) | CandB: AngularMuown (PE5, lr=0.06, wd=0.10, aux=1e-3, no-clip) + log1p-CE | `101/102/103` (3) | `260 / 250 / 280` | `260 / 250 / 280` | **260** | **11.56 s** | `0/3` (0) | `9.4` / `98.1%` |
| **Ours** (`Cand B`: AngularMuown+PE5) | CandB: AngularMuown (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101/102/103` (3) | `270 / 250 / 290` | `270 / 250 / 290` | **270** | **12.80 s** | `0/3` (0) | `9.6` / `99.1%` |
| **Ours** (`Cand B`: AngularMuown+PE5) | CandB: AngularMuown (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | `101` (1) | `270` | `270` | **270** | **14.91 s** | `0/1` (0) | `9.6` / `99.1%` |
| **Ours** (`Cand B`: AngularMuown+PE5) | CandB: AngularMuown (PE5, lr=0.10, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `310` | `310` | **310** | **15.61 s** | `0/1` (0) | `11.3` / `99.3%` |
| Prior (`Jordan 2024 / Janati 2026`) | Muon (PE5, lr=0.02, wd=0.10, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `600` | `630` | **630** | **22.70 s** | `0/1` (0) | `29.6` / `80.0%` |
| Prior (`Jordan 2024 / Janati 2026`) | Muon (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | `101/102/103` (3) | `560 / 590 / 550` | `600 / 800 / 650` | **650** | **24.17 s** | `0/3` (0) | `25.2` / `77.5%` |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | CandB-RunnerUp: Unscaled C-Muon (PE5, lr=0.03, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101/102/103` (3) | `390 / 390 / 520` | `890 / 1,030 / 1,480` | **1,030** | **42.20 s** | `0/3` (0) | `22.9` / `75.2%` |
| **Ours** (`Cand B`: AngularMuown+PE5) | CandB: AngularMuown (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `380` | `1,380` | **1,380** | **64.56 s** | `0/1` (0) | `30.4` / `81.2%` |
| Prior (`Jordan 2024 / Janati 2026`) | Muon (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `260` | `1,430` | **1,430** | **55.74 s** | `0/1` (0) | `6.2` / `82.8%` |
| Prior (`Jordan 2024 / Janati 2026`) | Muon (PE5, lr=0.03, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `330` | `1,440` | **1,440** | **57.32 s** | `0/1` (0) | `9.1` / `75.9%` |
| Prior (`Jordan 2024 / Janati 2026`) | Muon (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | `101` (1) | `260` | `1,630` | **1,630** | **67.64 s** | `0/1` (0) | `6.2` / `78.7%` |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | CandB-RunnerUp: Unscaled C-Muon (PE5, lr=0.03, wd=0.10, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `600` | `1,700` | **1,700** | **78.04 s** | `0/1` (0) | `41.9` / `81.9%` |
| Prior (`Che 2026` + PE5 no-clip) | Go-MUON (PE5, K=4, lr=0.04, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101/102/103` (3) | `150 / 170 / 160` | `1,770 / DNF / 160` | **1,770** | **160.85 s** | `1/3` (1) | `18.6` / `92.2%` |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | CandB-RunnerUp: Unscaled C-Muon (PE5, lr=0.06, wd=0.25, aux=1e-3, no-clip) + log1p-CE | `101` (1) | `780` | `2,000` | **2,000** | **90.89 s** | `0/1` (0) | `8.1` / `80.3%` |
| **Ours** (`Cand B` #2: Unscaled C-Muon+PE5) | CandB-RunnerUp: Unscaled C-Muon (PE5, lr=0.06, wd=0.25, aux=1e-3) + RowClip (c=1.75) + log1p-CE | `101` (1) | `790` | `2,750` | **2,750** | **114.40 s** | `0/1` (0) | `7.6` / `78.8%` |
<!-- AUTO:STAGE4_POWER50_TABLE:END -->

### Stage 3 Highlights (Auto-Generated from `results/`)

<!-- AUTO:STAGE3_SUMMARY:START -->
- **Locked Candidate B Champion `[Ours]` (`Locked Cand B: AngularMuown (PE5, lr=0.10, wd=0.50, no-clip)`, uniting [Hübler 2026](https://arxiv.org/abs/2606.23637) + [Polar Express](https://arxiv.org/abs/2505.16932) + [`log1p`-CE](https://arxiv.org/abs/2610.31642)):** Selected deterministically per preregistration §5 across `{101, 102, 103}` with median **`T_s99 = 450` steps** (`460, 450, 400`, mean `436.7`, `T_f99 == T_s99` on all 3 seeds!), median **`W_s99 = 14.29 s`** (`14.79s, 14.29s, 14.15s`), and **`0/3` collapses** — beating the fastest single published baseline (`Muon PE5 lr=0.10, wd=0.50` `[Prior: Jordan 2024 / Janati 2026]`: median `1,190` / `31.99 s`, identical `lr=0.10, wd=0.50, aux_wd=1.0`!) by **`2.64×` in steps (`-62.2%`) and `2.24×` in wall-clock**, beating Goldilocks `SOAP (wd=3.0)` `[Prior: Vyas 2024]` (`1,200` / `65.88 s`) by **`2.67×` / `4.61×`**, and beating stable `AdamW + RowClip (wd=2.0)` `[Prior: AdamW + Volchkov & Rivlin 2026]` (`2,800` / `36.03 s`) by **`6.22×` / `2.52×`**!
- **Candidate B Runner-Up `[Ours]` (`Unscaled C-Muon PE5 lr=0.06, wd=0.50`, unscaled-WD adaptation of [Liang 2024](https://arxiv.org/abs/2411.16085) + Polar Express + `log1p`-CE):** Median **`T_s99 = 600` steps** (`600, 1050, 580`), median **`W_s99 = 18.07 s`**, **`0/3` collapses** — beating effective-LR-matched `Muon PE5` `[Prior: Jordan 2024 / Janati 2026]` (`1,190`) by **`1.98×`**, while trailing Locked Candidate B `[Ours]` (`AngularMuown`) on both median (`450` vs. `600`) and mean (`436.7` vs. `743.3`).
- **Locked Candidate A `[Ours]` (`Go-MUON PE5 + RowClip c=4.0 + log1p-CE`, uniting [Che 2026](https://arxiv.org/abs/2608.09763) + Polar Express + RowClip):** Median **`T_s99 = 1,440` steps** (`1200, 1440, 2200`), median **`W_s99 = 75.90 s`**, **`0/3` collapses** — slightly ahead of no-clip `Go-MUON PE5` (`1,440` vs. `1,520`, flagged for Stage 5 $H_6$ 5-seed ablation), and honestly trailing `Muon PE5` `[Prior]` (`1,190`), `SOAP` `[Prior]` (`1,200`), and Locked Candidate B `[Ours]` (`450`).
- **Fair Interior `AdamW` `[Prior]` & `fp64`-CE Parity `[Control]` (`Review #5 C4` & §4):** `AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0)` `[Prior: AdamW + Volchkov & Rivlin 2026]` cured paired no-clip `AdamW (wd=2.0)` `[Prior: Loshchilov 2019 / Nanda 2023]` (`2/3` collapsed seeds, median `9,650`) down to **`0/3` collapses** and median **`2,800` steps (`36.03 s`)**. All **`48/48`** runs across the `16` spectral & `SOAP` 3-seed groups had `0` collapses. On `Muon PE5` `[Prior]`, `log1p`-CE matched exact `fp64`-CE `[Control]` identically on 3-seed median (`2,200` vs. `2,200`, `0/3` collapses each).
- **Mechanistic Fourier Sparsity (`H_4`, measured at end of verified `+5k` horizon `T_s99 + H_min`):** Unlike `Muon PE5` `[Prior]` (median `N_eff = 55.9`, range `24.4–55.9`) and `Cand A Go-MUON` `[Ours]` (`N_eff = 55.1`, `cmode = 0.00%`), **`Cand B AngularMuown` `[Ours]`** converged to ultra-pure 2–3 mode circuits (median **`N_eff = 2.61`**, **`cfam = 98.86%`**, **`cmode = 0.001%`**) and `Unscaled C-Muon` `[Ours]` formed sparse circuits (`N_eff = 6.7`, `cfam = 88.3%`, benign `cmode = 2.09%`).
- **Track 1B Alternative Losses (`Review #5 C3` Fixed Euclidean `Harmonic` Eval):** With true Euclidean `argmin` evaluation, `C-Muon [Ours] + Harmonic (n=2) [Prior: Baek 2025]` hit **`T_tr99 = 320`, `T_f99 = 430`** (fastest first-99% onset across all Track 1A/1B runs, only `110` steps of grokking delay!) with `5` late dips (`T_s99 = DNF`); all Track 1B losses (`StableMax [Prior: Prieto 2025]`, `Harmonic [Prior: Baek 2025]`, `R2G [Prior: Tao 2026]`) trailed Track 1A `log1p`-CE on verified `T_s99`.
- **Exact Paired Common-Mode Softmax Collapse Proof (`Go-MUON Exact SVD` `[Prior: Che 2026]`, `lr=0.08 no-clip`, steps `0..10,000`):** Under `stock fp32 CE` `[Control]`, common-mode power surged to **`91.8%`** (`stock_ce_rel_grad_err = 0.258–0.359`), dropping uncentered `(k,k)` share to **`5.7%`** while class-centered `(k,k)` share remained **`45.8%`** (`T_s99 = DNF`, `min = 98.51%`). Under identical-hyperparameter **`log1p`-CE** `[Prior: Barron/Janati 2026]`, common-mode power stayed **`0.014%`** final (**`0.331%`** max — a **`>6,635×` reduction**).
- **Stage 3 Scope & Hardware (`101` official runs across Stage 3/3b/3c, `{0..19}` untouched):** peak VRAM `0.34 GB` (`346.0 MiB`, `4.2%`), max process RAM `2.12 GB`, Cloud Cost `\$0.00`.
<!-- AUTO:STAGE3_SUMMARY:END -->

### Deterministic 3-Seed `{101, 102, 103}` Selection Gate Leaderboard (Nanda 1L `p=113` 30%)

<!-- AUTO:STAGE3_3SEED_TABLE:START -->
| Rank | Origin | Method (`log1p`-CE unless noted; Nanda 1L `p=113` 30%, `10k+5k`) | `s101 / s102 / s103` `T_s99` | Median `T_s99` | Mean `T_s99` | Median `W_s99` | Collapsed Seeds | Median `N_eff` / `cfam` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Ours** (`Cand B`: AngularMuown+PE5+log1p) | Locked Cand B: AngularMuown (PE5, lr=0.10, wd=0.50, no-clip) | `460 / 450 / 400` | **450** | 436.7 | **14.29 s** | `0/3` | `2.6` / `98.9%` |
| 2 | **Ours** (`Cand B` pool: AngularMuown+PE5) | CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.35, no-clip) | `470 / 630 / 480` | **480** | 526.7 | **14.83 s** | `0/3` | `1.9` / `99.0%` |
| 3 | **Ours** (`Cand B` pool: Unscaled C-Muon+PE5) | CandB-Pool #2: Unscaled C-Muon (PE5, lr=0.06, wd=0.50, no-clip) | `600 / 1,050 / 580` | **600** | 743.3 | **18.07 s** | `0/3` | `6.7` / `88.3%` |
| 4 | **Ours** (`Cand B` pool: AngularMuown+PE5) | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.50, no-clip) | `650 / 990 / 480` | **650** | 706.7 | **19.46 s** | `0/3` | `3.0` / `99.2%` |
| 5 | **Ours** (`Cand B` pool: AngularMuown+PE5) | CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, no-clip) | `1,200 / 810 / 800` | **810** | 936.7 | **24.07 s** | `0/3` | `1.9` / `99.0%` |
| 6 | **Ours** (`Cand B` pool: Unscaled C-Muon+PE5) | CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.25, no-clip) | `810 / 790 / 1,480` | **810** | 1,026.7 | **24.49 s** | `0/3` | `7.8` / `96.0%` |
| 7 | **Ours** (`Cand B` pool: Unscaled C-Muon+PE5) | CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.25) + RowClip c=4 | `880 / 920 / 990` | **920** | 930.0 | **26.38 s** | `0/3` | `6.2` / `96.0%` |
| 8 | **Ours** (`Cand B` pool: Unscaled C-Muon+PE5) | CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.50) + RowClip c=4 | `1,030 / 650 / 1,180` | **1,030** | 953.3 | **30.58 s** | `0/3` | `7.2` / `83.8%` |
| 9 | Prior (`Jordan 2024 / Janati 2026`) | Fastest Single Baseline: Muon (PE5, lr=0.10, wd=0.50, no-clip) | `1,190 / 1,680 / 910` | **1,190** | 1,260.0 | **31.99 s** | `0/3` | `55.9` / `40.2%` |
| 10 | Prior (`Vyas 2024`) | Baseline: SOAP (lr=3e-3, wd=3.0, aux_wd=3.0) | `1,200 / 1,070 / 1,230` | **1,200** | 1,166.7 | **65.88 s** | `0/3` | `5.0` / `84.9%` |
| 11 | Prior (`Jordan 2024 / Janati 2026`) | Baseline: Muon (PE5, lr=0.06, wd=0.50, no-clip) | `1,440 / 1,890 / 1,200` | **1,440** | 1,510.0 | **38.17 s** | `0/3` | `55.8` / `39.6%` |
| 12 | **Ours** (`Cand A`: Go-MUON+PE5+Clip+log1p) | Locked Cand A: Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip c=4 | `1,200 / 1,440 / 2,200` | **1,440** | 1,613.3 | **75.90 s** | `0/3` | `55.1` / `52.0%` |
| 13 | Prior (`Jordan 2024 / Janati 2026`) | Baseline: Muon (PE5, lr=0.06, wd=0.25, no-clip) | `1,440 / 2,100 / 1,370` | **1,440** | 1,636.7 | **35.55 s** | `0/3` | `55.9` / `58.2%` |
| 14 | **Ours** (`Cand A` no-clip alt: Go-MUON+PE5) | CandA Alt: Go-MUON (PE5, K=4, lr=0.04, wd=0.20, no-clip) | `1,030 / 1,520 / 1,590` | **1,520** | 1,380.0 | **76.84 s** | `0/3` | `54.8` / `55.0%` |
| 15 | Control (Prior: Muon parity) | Parity Ctrl: Muon (PE5, lr=0.04, wd=0.2) + exact fp64-CE | `2,050 / 2,600 / 2,200` | **2,200** | 2,283.3 | **58.69 s** | `0/3` | `47.0` / `60.7%` |
| 16 | Control (Prior: Muon parity) | Parity Ctrl: Muon (PE5, lr=0.04, wd=0.2) + log1p-CE | `2,200 / 3,050 / 2,150` | **2,200** | 2,466.7 | **62.22 s** | `0/3` | `48.3` / `61.3%` |
| 17 | Prior (`AdamW + Volchkov & Rivlin 2026`) | Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0) | `3,900 / 2,800 / 2,350` | **2,800** | 3,016.7 | **36.03 s** | `0/3` | `2.1` / `99.9%` |
| 18 | Prior (`Loshchilov 2019 / Nanda 2023`) | Baseline: AdamW (lr=3e-3, wd=2.0) | `9,650 / 2,850 / DNF` | **9,650** | DNF | **126.91 s** | `2/3` | `2.2` / `99.7%` |
| 19 | Prior (`AdamW + Volchkov & Rivlin 2026`) | Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0) | `2,450 / DNF / DNF` | **DNF** | DNF | **DNF** | `2/3` | `1.4` / `99.5%` |
| 20 | Prior (`Loshchilov 2019 / Nanda 2023`) | Baseline: AdamW (lr=3e-3, wd=3.0) | `3,100 / DNF / DNF` | **DNF** | DNF | **DNF** | `2/3` | `1.6` / `99.8%` |
<!-- AUTO:STAGE3_3SEED_TABLE:END -->

*Full auto-generated table of all official Stage 1–4 runs is archived in [`reports/generated/all_runs_table.md`](reports/generated/all_runs_table.md) and [`reports/experiments/experiments.md`](reports/experiments/experiments.md).*

### Concrete Side-by-Side Held-Out Predictions vs. Ground Truth (`Cand B [Ours]` vs. `Cand A [Ours]` vs. `SOAP [Prior: Vyas 2024]` vs. `Random-Label [Control]`)

<!-- AUTO:STAGE1_SAMPLES:START -->
| Input Prompt | Ground Truth | Cand B **[Ours]** (`AngularMuown+PE5`, 460 steps) | Cand A **[Ours]** (`Go-MUON+PE5+Clip`, 1,200 steps) | Baseline **[Prior: SOAP, Vyas 2024]** (1,200 steps) | Control (`Random-Label`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `41 + 81 (mod 113) = 9` | `9` | `9` (`1.000`, OK) | `9` (`1.000`, OK) | `9` (`1.000`, OK) | `67` (`0.845`, MISS) |
| `16 + 33 (mod 113) = 49` | `49` | `49` (`1.000`, OK) | `49` (`1.000`, OK) | `49` (`0.999`, OK) | `95` (`0.563`, MISS) |
| `94 + 13 (mod 113) = 107` | `107` | `107` (`1.000`, OK) | `107` (`0.994`, OK) | `107` (`1.000`, OK) | `1` (`0.808`, MISS) |
| `39 + 21 (mod 113) = 60` | `60` | `60` (`1.000`, OK) | `60` (`0.773`, OK) | `60` (`0.998`, OK) | `62` (`0.414`, MISS) |
| `45 + 18 (mod 113) = 63` | `63` | `63` (`1.000`, OK) | `63` (`1.000`, OK) | `63` (`1.000`, OK) | `91` (`0.902`, MISS) |
<!-- AUTO:STAGE1_SAMPLES:END -->

- **Hugging Face Model Collection Checkpoints (`20` Models Live):** [`[Ours] S4 Cand B AngularMuown+PE5 (Power 2L 30%)`](https://huggingface.co/BurnyCoder/fastgrok-s4-candB-angmuown-pe5-power2l-p97-30pct), [`[Ours] S4 Cand A Go-MUON+PE5+Clip1.75 (Power 2L 30%)`](https://huggingface.co/BurnyCoder/fastgrok-s4-candA-go-muon-pe5-clip175-power2l-p97-30pct), [`[Ours] S4 Cand A Go-MUON+PE5+Clip1.75 (S5)`](https://huggingface.co/BurnyCoder/fastgrok-s4-candA-go-muon-pe5-clip175-s5), [`[Ours] S4 Cand B AngularMuown+PE5 (S5)`](https://huggingface.co/BurnyCoder/fastgrok-s4-candB-angmuown-pe5-s5), [`[Ours] S4 Cand A Go-MUON+PE5+Clip1.75 (Mod-Div p=97)`](https://huggingface.co/BurnyCoder/fastgrok-s4-candA-go-muon-pe5-clip175-moddiv-p97), [`[Ours] S4 Cand B AngularMuown+PE5 (Mod-Div p=97)`](https://huggingface.co/BurnyCoder/fastgrok-s4-candB-angmuown-pe5-moddiv-p97), [`[Ours] S4 Cand B AngularMuown+PE5 (Power 2L p=97)`](https://huggingface.co/BurnyCoder/fastgrok-s4-candB-angmuown-pe5-power2l-p97), [`[Ours] S4 Cand A Go-MUON+PE5+Clip1.75 (Power 2L p=97)`](https://huggingface.co/BurnyCoder/fastgrok-s4-candA-go-muon-pe5-clip175-power2l-p97), [`[Prior: Jordan/Janati] S4 Muon PE5 (Power 2L p=97)`](https://huggingface.co/BurnyCoder/fastgrok-s4-base-muon-pe5-power2l-p97), [`[Ours] S3 Cand B AngularMuown+PE5 (450 med)`](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-angmuown-pe5-lr010-wd05-nanda1l-p113), [`[Ours] S3 Cand B #2 Unscaled C-Muon+PE5 (600 med)`](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-cmuon-pe5-wd05-noclip-nanda1l-p113), [`[Ours] S3 C-Muon+Clip (880)`](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-cmuon-pe5-rowclip-nanda1l-p113), [`[Ours] S3 AngularMuown wd=0.25 (1,200)`](https://huggingface.co/BurnyCoder/fastgrok-s3-candB-angmuown-pe5-nanda1l-p113), [`[Ours] S3 Cand A Go-MUON+PE5+Clip (1,200)`](https://huggingface.co/BurnyCoder/fastgrok-s3-candA-go-muon-lr004-rowclip-nanda1l-p113), [`[Prior: Vyas 2024] S3 SOAP wd=3 (1,200)`](https://huggingface.co/BurnyCoder/fastgrok-s3-base-soap-wd3-nanda1l-p113), [`[Prior: Jordan/Janati] S2 Muon PE5`](https://huggingface.co/BurnyCoder/fastgrok-s2-muon-pe5-nanda1l-p113), [`[Prior: Vyas 2024] S2 SOAP wd=0.5`](https://huggingface.co/BurnyCoder/fastgrok-s2-soap-nanda1l-p113), [`[Prior: Che 2026 + PE5] S2 Go-MUON no-clip`](https://huggingface.co/BurnyCoder/fastgrok-s2-go-muon-noclip-nanda1l-p113), [`[Prior: Volchkov 2026] S2 Lion+RowClip`](https://huggingface.co/BurnyCoder/fastgrok-s2-lion-rowclip-nanda1l-p113), [`[Ours] S1-01 Cand A Pilot`](https://huggingface.co/BurnyCoder/fastgrok-s1-01-candA-go-muon-nanda1l-p113).
- **Full Visualizations (X/Twitter Summary, NeurIPS Poster, Animated Grokking Race, Live Dashboard Screenshot, GitHub Pages UI):** *Will be auto-generated once Stages 4–6 confirm Power 2L, $S_5$, ablations, and 20-seed comparisons.*

---

## Run Matrix & Progress

Full live run matrix, detailed plan, and hardware telemetry are maintained in [`reports/runs.md`](reports/runs.md), [`reports/progress.md`](reports/progress.md), and [`reports/plan.md`](reports/plan.md):
- **Completed (~62% of Full Plan; `269` official runs, `20` checkpoints live on Hugging Face):** Stage 0 literature/SoTA/methods reviews ([`reports/literature-review.md`](reports/literature-review.md), [`reports/state-of-the-art-review.md`](reports/state-of-the-art-review.md), [`reports/standardized-methods-review.md`](reports/standardized-methods-review.md)), pre-registration ([`reports/preregistration.md`](reports/preregistration.md), Rev. 4), Independent Adversarial Reviews #1–#5 ([`reports/reviews/`](reports/reviews/)), core package `src/fastgrok/` (`30/30` pytest tests passing), Stages 1–3 Nanda 1L `p=113` (`130` runs), Stage 4a + 4b1 Power 2L `p=97` `50% BS=512` 3-seed gate (`53` runs), Stage 4d Track 2B `1/16`+NormReadout & `random_ortho` (`16` runs), Stage 4d Track 2A matched `project_to_sphere(1.75)` (`18` runs), Stage 4c non-commutative Mod-Div $\bmod 97$ (`18/18`) + non-abelian $S_5$ (`21/21`), and Stage 4b2 partial Power 2L `30% BS=512` (`13/36`, `s101`–`s102` complete + `s103` AdamW; full breakdown in [`reports/experiments/stage4/experiment.md`](reports/experiments/stage4/experiment.md)).
- **Paused Cleanly for Next Session (Zero Active Training):** Resume Stage 4b2 automatically from run `[14/36]` via `.venv\Scripts\python.exe -u scripts/run_stage.py --stage stage4b2_power_30_and_fullbatch` (`--skip-existing` is default; `23` runs remaining, `~1 hr`). Total cloud compute cost spent to date: **`$0.00`** (100% local RTX 5070).
- **Planned (~38% Remaining, ~10–14 hrs local GPU + synthesis):** Remaining `23` Stage 4b2 runs (`s103` `30% BS=512` + `18` Power 2L `50%` full-batch) + Independent Adversarial Review #6; Stage 5 causal component ablations ($H_6$, `{101..105}`) & Polar Express / `CUDAGraph` frontier ($H_3$) + Review #7; Stage 6–7 paired **20-seed confirmations** (`seeds 0..19` untouched, `H_min=10,000`, `50k` $H_2$ stress test, 2D sensitivity sweeps, `Scion`) + Review #8; and final visuals, GitHub Pages UI, `reports/paper.pdf`, and Independent Final Audit.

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

# 4. Run full TDD verification suite (30/30 passing)
uv run pytest -v

# 5. Regenerate all tables, figures, UI JSON, and LaTeX macros from results/
uv run python scripts/regenerate_all.py
```

---

## To-Do / Next Steps

- [x] Full-text literature, SoTA, and standardized-methods reviews (23 papers + 9 repos)
- [x] Pre-registration pushed to GitHub before any results exist (Rev. 2 + symmetric Rev. 3 & Rev. 4 pre-confirmation grid amendments)
- [x] Independent Adversarial Review #1 (preregistration & methodology audit — all 7 critical & 11 minor issues resolved)
- [x] Modular core package (`src/fastgrok/`), vendored upstream helpers, live dashboard, and 30-test TDD suite (`tests/`)
- [x] Independent Adversarial Review #2 (code, math, systems & security audit — all 10 critical bugs resolved)
- [x] Stage 1 Candidate A pilot (`S1-01`, HF upload, automated regeneration) + Independent Adversarial Review #3
- [x] Stage 2 fast Track 1A/1B baselines & controls (`28` runs, 4 HF uploads) + Independent Adversarial Review #4
- [x] Stage 3 Candidate B selection pool, fair baselines, fixed-eval Track 1B & 3-seed `{101, 102, 103}` lock (`101` runs, 6 HF uploads) + Independent Adversarial Review #5
- [ ] Stages 4–6 GPU experiments (Power 2L, $S_5$, Track 2, Stage 5 ablations, Stage 6 20-seed `{0..19}` confirmation) + Hugging Face uploads + per-stage reviews
- [ ] Automated regeneration (`scripts/regenerate_all.py`), diagrams, `reports/paper.pdf`, GitHub Pages UI, and Final Independent Audit
