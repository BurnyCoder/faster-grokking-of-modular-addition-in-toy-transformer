# Pre-Registration (Rev. 2 — Post-Adversarial-Review #1): Surpassing State-of-the-Art Grokking Speed in Modular-Addition Toy Transformers

**Timestamp:** 2026-12-30 (Revised and pushed to GitHub **before any experimental runs exist**, incorporating all 7 critical blocking fixes from [`reports/reviews/review_01_preregistration.md`](reviews/review_01_preregistration.md))  
**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Repository:** `BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer`  
**Prior Grounding:** [literature-review.md](literature-review.md), [state-of-the-art-review.md](state-of-the-art-review.md), [standardized-methods-review.md](standardized-methods-review.md).

---

## 1. Research Question

Can we surpass the current published empirical state of the art for grokking modular addition $(a+b)\bmod p$ in **unmodified canonical toy Transformers with identical standard initialization (Track 1A)**—specifically **Go-MUON** (Che, 2026, [arXiv:2608.09763](https://arxiv.org/abs/2608.09763)), **Clip to Grok (`Lion + Per-Row L2 Clip`)** (Volchkov & Rivlin, 2026, [`NiftyliuS/cliptogrok`](https://github.com/NiftyliuS/cliptogrok)), **Muon / Lean5 + accurate CE** (Wang, 2026, [arXiv:2607.20512](https://arxiv.org/abs/2607.20512); Janati et al., 2026, [arXiv:2608.07436](https://arxiv.org/abs/2608.07436)), **$\perp$Grad / StableMax** (Prieto et al., 2025, [arXiv:2501.04697](https://arxiv.org/abs/2501.04697)), **SOAP** (Vyas et al., 2024, [arXiv:2409.11321](https://arxiv.org/abs/2409.11321)), **Grokfast-EMA** (Lee et al., 2024, [arXiv:2405.20233](https://arxiv.org/abs/2405.20233)), and Goldilocks-tuned **AdamW**—simultaneously in:
1. **Algorithmic efficiency:** optimization steps to **sustained** $\ge 99\%$ test accuracy ($T_{\text{sustained}}^{99}$, verified for $H_{\min} = 10{,}000$ post-crossing steps with zero truncation loophole), and
2. **Wall-clock efficiency:** CUDA-synchronized GPU runtime to sustained $\ge 99\%$ test accuracy ($W_{\text{sustained}}^{99}$ on the identical GPU-resident harness),
while eliminating post-grokking collapse and generalizing to **non-commutative** algebraic controls ($S_5$ permutation composition and modular division $\bmod 97$)?

---

## 2. Locked Candidate Definitions & Track Discipline

- **Track 1A (Strictly Frozen Architecture + Identical Standard Initialization $W_0$ + Cross-Entropy):** Every method starts from the **exact same $W_0$** per seed (`init_norm=None` for all clipping methods!).
  - **Candidate A (Locked):** `Go-MUON (Polar Express 5, K=4, float64 trace-normalized OAS, Eq. 35 aspect scale)` + `Barron/Janati accurate CE (softplus-logsumexp)` + `Per-Row L2 Weight Norm Clipping (decoder layers only, init_norm=None)`.
  - **Candidate B (Locked after Stage 3 Screening on `{101, 102, 103}`):** Exactly **one** curvature-free spectral matrix-sign optimizer selected deterministically on screening seeds `{101, 102, 103}` from `{Muon, NorMuon, MuonHyperball, AngularMuown, Unscaled C-Muon}` (with 5-step Polar Express) + `Per-Row L2 Weight Norm Clipping (init_norm=None)` + `accurate CE`, frozen in Git before touching confirmation seeds `{0..19}`.
  - **Mandatory Track 1A Primary Baselines (all independently Goldilocks-screened on `{101, 102, 103}`):** `Go-MUON (Exact SVD) + accurate CE`, `Go-MUON (Polar Express 5) + accurate CE (no clip)`, `Go-MUON (Exact SVD) + stock fp32 CE`, `Lion + RowClip (init_norm=None)`, `Lion (no-clip)`, `AdamW + RowClip (init_norm=None)`, `Muon (NS-5) + accurate CE`, `Lean5 + accurate CE`, `SOAP + accurate CE`, `OrthoGrad + AdamW/SGD`, `Grokfast-EMA + AdamW`, `EGD-RSVD (r=36)`, plain $\ell_2$ `GradNorm`, and Goldilocks-tuned `AdamW` ($\beta_2=0.98$).
- **Track 1B (Frozen Architecture + Alternative Loss / Rep Regularizer):** `StableMax`, `Harmonic Loss`, `R2G` (derangement, batch-normalized, input/query `{a,b,=}` values only — zero target leakage).
- **Track 2 (Matched Controlled Initialization / Readout Geometry, Vetted on $S_5$):** Applies `project_to_sphere(c)` (`cliptogrok` init) or `1/16` embedding init + normalized readout (`2611.03156`) **equally across ALL baselines and candidates**, plus rigid Spherical topology negative control on $S_5$.

---

## 3. Pre-Specified Hypotheses & Explicit Falsification Criteria

### Hypothesis $H_1$ (Algorithmic SoTA on Frozen Canonical Toy Transformers — Track 1A)
- **Primary Contrast Family (Strictly Locked, $M = 6$ total):** Across the 3 primary benchmark regimes (`Nanda 1L p=113 30% full-batch`, `Power 2L p=97 50% BS=512`, `Power 2L p=97 30% BS=512`), we test ONLY **2 primary contrasts per benchmark**: (1) locked Candidate A vs. the single fastest screening-selected single baseline on that benchmark, and (2) locked Candidate B vs. that same fastest baseline ($M = 6$ total contrasts; smallest Holm–Bonferroni threshold $\alpha/6 = 0.00833 \gg p_{\min}(N=20) = 1.9 \times 10^{-6}$). All other pairwise contrasts are secondary/exploratory.
- **Statement:** At least one of Candidate A or Candidate B achieves a statistically significantly lower median $T_{\text{sustained}}^{99}$ than the fastest reproduced single SoTA baseline by $\ge 20\%$ across $N = 20$ paired confirmation seeds `{0..19}` with Holm–Bonferroni corrected two-sided paired Wilcoxon $p < 0.05$ and post-crossing collapse rate $\le 5\%$ ($\le 1/20$ seeds).
- **Falsification Criterion:** $H_1$ is **falsified** on a benchmark if neither Candidate A nor Candidate B beats the fastest single reproduced baseline by $\ge 20\%$ with Holm-corrected $p < 0.05$ ($M=6$), OR if both exceed a $5\%$ ($>1/20$) collapse rate.

### Hypothesis $H_2$ (Causal Cure of Post-Grokking Collapse)
- **Statement:** Replacing stock `float32` `F.cross_entropy` with Barron/Janati cancellation-resistant `softplus-logsumexp` (`log1p`-CE) (and/or `RowClip`) reduces post-grokking collapse rate ($<95\%$ after crossing $99\%$) in `Go-MUON` and `Muon` on unnormalized Nanda 1L $p=113$ over $H_{\min}=10{,}000$ post-crossing steps ($N=20$, two-sided Fisher's exact $p < 0.05$) and maintains $0/5$ collapses through a $50{,}000$-step long-horizon stress test without slowing $T_{\text{first}}^{99}$ by $>10\%$.
- **Falsification Criterion:** Falsified if accurate CE yields $>1/20$ collapses, fails Fisher's exact $p < 0.05$ vs. stock `float32` CE (when stock CE collapses), or degrades median $T_{\text{first}}^{99}$ by $>10\%$.

### Hypothesis $H_3$ (Wall-Clock & Systems SoTA — Decoupled Algorithmic vs. Systems Attribution)
- **$H_{3a}$ (Algorithmic Wall-Clock on Matched GPU-Resident Harness):** Replacing exact compact SVD in `Go-MUON` with 5-step **Polar Express** achieves $\ge 1.3\times$ lower steady-state $W_{\text{sustained}}^{99}$ (excluding eval overhead) than exact-SVD `Go-MUON + log1p-CE` on the identical GPU-resident harness without degrading median $T_{\text{sustained}}^{99}$ by $>10\%$.
- **$H_{3b}$ (Pure Systems Wall-Clock Ablation):** On the exact same optimizer, our GPU-resident + zero-sync + fused-SDPA + `torch.cuda.CUDAGraph` / `torch.compile` loop achieves $\ge 3\times$ lower steady-state $W_{\text{sustained}}^{99}$ than naive reference PyTorch loops (CPU-to-GPU per-batch transfer + per-step `.item()` + dynamic mask allocation).
- **Falsification Criterion:** Each sub-hypothesis is independently falsified if its respective speedup threshold fails across 5 timed steady-state runs on our RTX 5070 (TF32 disabled, CUDA-synchronized).

### Hypothesis $H_4$ (Orbit-Safe Mechanistic Verification)
- **Statement:** Faster grokking under Candidate A and Candidate B corresponds to: (a) earlier rise of **task-aligned $(k,k)$ addition-family non-constant power share** (separating genuine circuits 28–91% from lookup memorizers ~1%, per Janati et al. `2608.07436` §5/App. L) and lower adaptive $K_{95}$ relative to memorizer controls; (b) reduced radial Naïve Loss Minimization alignment $|\cos(G, W)|$ post-memorization; (c) lower spectral norm $\|\mathbf{W}\|_2$ and exact zero-sum logit gradients $|\mathbf{1}^\top g| < 10^{-5}$. We additionally measure whether `RowClip` shifts Muon/Go-MUON's distributed Fourier effective mode count $N_{\text{eff}} = 1/\sum q_i^2$ toward sparser circuits.
- **Falsification Criterion:** Falsified if the winning candidate shows slower $(k,k)$ power-share rise than baselines or fails to suppress $|\cos(G,W)|$ / $|\mathbf{1}^\top g|$.

### Hypothesis $H_5$ (Generality on Non-Commutative Controls)
- **Statement:** The winning Track 1A candidate accelerates **non-abelian $S_5$ permutation composition** (50% split, Power 2L, budget `50,000 + 10,000` steps) and **modular division $(a\cdot b^{-1})\bmod 97$** by $\ge 2\times$ in median $T_{\text{sustained}}^{99}$ over Goldilocks-tuned AdamW (with $\le 10\%$ DNF), whereas Track 2 rigid spherical topology fails on $S_5$.
- **Falsification Criterion:** Falsified if speedup over tuned AdamW is $<2\times$ or DNF exceeds $10\%$ on $S_5$ or mod-div.

### Hypothesis $H_6$ (Causal Component Necessity)
- **Statement:** Removing any component of Candidate A or B in Stage 5 causal ablations ($N=5$ screening seeds `{101..105}`, confirmed on `{0..19}` if retained) measurably worsens $T_{\text{sustained}}^{99}$, $W_{\text{sustained}}^{99}$, or collapse rate; any redundant component is pruned and explicitly reported as a negative result.

---

## 4. Exact Metrics, Evaluation Cadence & Stability Protocol

- **No-Truncation Stability Horizon:** Every training run executes `total_budget = search_budget + H_min`, with **$H_{\min} = 10{,}000$ steps** ($H_{\min} = 5{,}000$ for fast screening pilots). A step $t \le \text{search\_budget}$ qualifies as **$T_{\text{sustained}}^{99}$** iff held-out test accuracy $\ge 99.0\%$ at $t$ AND remains $\ge 99.0\%$ at **every** evaluation in $[t, t + H_{\min}]$! (Same definition for $T_{\text{sustained}}^{95}$.)
- **Exact Evaluation Cadence:** Evaluate test accuracy every **10 steps** for $t \le 2{,}000$ and every **50 steps** for $t > 2{,}000$, PLUS an **every-step training-accuracy drop trigger**: whenever training accuracy drops $< 99.0\%$ after initial memorization, immediately evaluate held-out test accuracy (0% missed joint collapses, per Janati et al. `2608.07436` §4.4).
- **Precision Hygiene:** Disable TF32 (`torch.backends.cuda.matmul.allow_tf32 = False`, `cudnn.allow_tf32 = False`) across all experiments (`2611.03156` §S6.1). Verify `float32` + `log1p`-CE matches an exact `float64`-CE control on 3 screening seeds.
- **Disambiguated Spectral Metrics:** Report both **IPR concentration** $\mathrm{IPR}_{\text{conc}} = \sum_i q_i^2 \in [1/M, 1]$ and **effective mode count** $N_{\text{eff}} = 1 / \sum_i q_i^2 \in [1, M]$, plus prefix restricted/excluded loss at $K \in \{5, 10, 20\}$, $(k,k)$ family power share, adaptive $K_{95}$, $\|\mathbf{W}\|_{\text{RMS}}$, $\|\mathbf{W}\|_2$, $\cos(G,W)$, and float64 training-only linear probe accuracy on any collapsed state.
- **DNF & Wall-Clock Accounting:** Separate $\text{DNF}_{\text{tr}}$ (never reached 99% train acc) from $\text{DNF}_{\text{te}}$ (memorized, never reached sustained 99% test acc); compute **RMST** over `search_budget`; report steps, epochs (full data passes), FLOPs, and CUDA-synced wall-clock $W_{\text{sustained}}^{99}$ (excluding eval/diagnostic overhead; reporting compile/graph warmup separately).

---

## 5. Strict Screening vs. Confirmation Protocol & Exact Grids

- **Screening Seeds (Strictly Disjoint):** `{101, 102, 103}` for hyperparameter Goldilocks screening & Stage 1–4 development; `{101, 102, 103, 104, 105}` for Stage 5 causal ablations.
- **Confirmatory Seeds (Strictly Untouched Until Freeze):** **`{0, 1, ..., 19}` ($N=20$ paired seeds)** sharing identical $W_0$ and identical train/test partitions per seed across all Track 1A methods.
- **Deterministic Screening Selection Rule:** Within each optimizer family on `{101, 102, 103}`, select the configuration with: (1) lowest median $T_{\text{sustained}}^{99}$ (DNF ranked as `search_budget + 1`), breaking ties by (2) lowest collapse count, then (3) lowest mean $T_{\text{sustained}}^{99}$, then (4) lowest $W_{\text{sustained}}^{99}$.
- **Exact Screening Grids (Track 1A):**
  - `AdamW` ($\beta_1=0.9, \beta_2=0.98$): $\eta \in \{3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}\} \times \lambda \in \{0.1, 0.5, 1.0, 3.0, 5.0\}$.
  - `Lion` / `Lion + RowClip`: $\eta \in \{3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}\}$, $\beta=(0.9, 0.97)$, $c \in \{1.0, 1.5, 1.75, 2.0, 2.5\}$ (and $\lambda \in \{0.0, 0.1, 1.0\}$ for no-clip).
  - `Muon` / `Lean5` / `NorMuon` / `MuonHyperball` / `AngularMuown` / `C-Muon`: $\eta_{\text{mat}} \in \{3\times 10^{-3}, 10^{-2}, 3\times 10^{-2}, 6\times 10^{-2}\}$, $\lambda_{\text{mat}} \in \{0.0, 0.05, 0.1, 0.5\}$ (or $c \in \{1.25, 1.75, 2.0, 2.5\}$ with `RowClip`), aux AdamW $\eta_{\text{aux}} \in \{3\times 10^{-4}, 10^{-3}\}$.
  - `Go-MUON` (Exact SVD / Polar Express / + RowClip): $\eta_{\text{mat}} \in \{10^{-2}, 3\times 10^{-2}, 8\times 10^{-2}, 1.6\times 10^{-1}\}$, $\beta=0.8$, $K=4$, $\beta_B=0.97$, $\lambda_{\text{mat}} \in \{0.0, 0.05, 0.1\}$ (or $c \in \{1.25, 1.75, 2.0, 2.5\}$ with `RowClip`).
  - `OrthoGrad` (+ AdamW / SGD): $\eta \in \{10^{-3}, 3\times 10^{-3}, 10^{-2}, 3\times 10^{-2}\}$, $\lambda = 0$.
  - `Grokfast-EMA` (+ AdamW): $\alpha \in \{0.95, 0.98\}$, $\lambda_{\text{gf}} \in \{2.0, 5.0\}$, $\lambda_{\text{wd}} \in \{0.005, 0.1, 1.0\}$.
  - `SOAP` / `EGD-RSVD (r=36)` / `GradNorm`: $\eta \in \{3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}\} \times \lambda \in \{0.0, 0.1, 1.0\}$.
- **Pre-/Post-Hoc Discipline:** Any exploratory test outside this grid is tagged `Post-Hoc` and confirmed on fresh held-out seeds `{200..219}` before claiming confirmatory status.

---

## 6. Pre-Confirmation Grid Amendment (Rev. 3 — Post-Stage-1 Pilot, Pre-Stage-2)

**Timestamp:** 2026-12-30 (Committed **before Stage 2 begins**, while confirmation seeds `{0..19}` remain 100% untouched.)  
**Trigger (Adversarial Review #3 C1):** During Stage 1 (`seed=101` only) on unnormalized Nanda 1L $p=113$ (30%), the narrow Rev. 2 `RowClip` grid ($c \le 2.5$), low spectral weight decay ($\lambda \le 0.1$), and low auxiliary LR ($\eta_{\text{aux}} \le 10^{-3}$) stalled at `87.45%` (`170328.log`) because bias-free no-LN Nanda 1L requires row norms `~3.0–3.5`, higher spectral WD ($\lambda \in [0.15, 0.30]$), and faster interface updates ($\eta_{\text{aux}} \in \{10^{-3}, 3\times 10^{-3}, 4\times 10^{-3}\}$).  
**Symmetric Expansion Applied Equally to ALL Track 1A Baselines & Candidates on `{101, 102, 103}`:**
- `RowClip` radius expanded symmetrically to $c \in \{1.25, 1.75, 2.0, 2.5, 4.0\}$ (plus `None`) for `Go-MUON`, `Muon`/`NorMuon`/`AngularMuown`/`C-Muon`, `Lion+RowClip`, and `AdamW+RowClip`.
- Spectral matrix WD expanded symmetrically to $\lambda_{\text{mat}} \in \{0.0, 0.05, 0.1, 0.2, 0.25, 0.5\}$ and auxiliary interface AdamW expanded symmetrically to $\eta_{\text{aux}} \in \{3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}, 4\times 10^{-3}\}$ and $\lambda_{\text{aux}} \in \{0.1, 0.5, 0.8, 1.0, 2.0\}$.
- **Confirmation Integrity:** All Stage 1–3 runs using Rev. 3 expanded settings are explicitly tagged `Exploratory / Rev. 3 Grid`, frozen in Git before touching confirmation seeds `{0..19}`, and—per §5's strict Pre-/Post-Hoc rule—any winning configuration selected outside the original Rev. 2 grid will also be verified on fresh held-out confirmation seeds (`{0..19}`, strictly untouched by any Stage 1–5 run; plus `{200..219}` if post-hoc refinement occurs after Stage 6).

---

## 7. Pre-Confirmation Grid Amendment (Rev. 4 — Post-Adversarial-Review #5, Pre-Stage-4)

**Timestamp:** 2026-12-31 (Committed **before Stage 3b closure & Stage 4 begin**, while confirmation seeds `{0..19}` remain **100% untouched** across all `results/`, `checkpoints/`, and `logs/`.)  
**Trigger (Independent Adversarial Review #5 C2/C3/C4/M2, [`review_05_stage3.md`](reviews/review_05_stage3.md)):**
1. Empirical inspection of `CautiousMuon` (`lr=0.06, wd=0.50`) revealed that `c_scale = 1 / mask.mean() ≈ 1.66×–1.98×` inflates effective Frobenius step norm by `1.38×–1.43×` (equivalent to `Muon` at `lr ≈ 0.085–0.12` and relative `wd ≈ 0.35`), requiring symmetric higher-LR screening of plain `Muon` and `AngularMuown`.
2. Monotonic improvement of `SOAP` through `wd=3.0`, instability of `AdamW (lr=3e-3, wd=3.0)` on `s102/s103`, and untested `AngularMuown (wd=0.50)` / `C-Muon (wd=0.50) + RowClip` (`s102/s103`) required symmetric grid expansion before locking Candidate B or the fastest single baseline.
3. Discovery of the Track 1B `Harmonic Loss` dot-product evaluation bug (C3) required fixing `predict_logits` to Euclidean `argmin_c ||w_c - h||_2` and re-running the corrupted `S3-02` Harmonic cells.

**Symmetric Rev. 4 Grid Additions Applied Equally Across Families on Screening Seeds `{101, 102, 103}`:**
- `Muon` / `AngularMuown` / `C-Muon`: $\eta_{\text{mat}} \in \{3\times 10^{-3}, 10^{-2}, 3\times 10^{-2}, 4\times 10^{-2}, 6\times 10^{-2}, 8\times 10^{-2}, 10^{-1}, 1.2\times 10^{-1}\}$, $\lambda_{\text{mat}} \in \{0.0, 0.05, 0.1, 0.2, 0.25, 0.35, 0.5\}$.
- `Go-MUON`: $\eta_{\text{mat}} \in \{10^{-2}, 3\times 10^{-2}, 4\times 10^{-2}, 6\times 10^{-2}, 8\times 10^{-2}, 1.6\times 10^{-1}\}$, $\lambda_{\text{mat}} \in \{0.0, 0.05, 0.1, 0.2, 0.25, 0.5\}$.
- `AdamW` / `AdamW+RowClip` / `SOAP` / `EGD-RSVD` / `Lion+RowClip` / `Grokfast-EMA`: $\eta \in \{3\times 10^{-4}, 10^{-3}, 2\times 10^{-3}, 3\times 10^{-3}, 6\times 10^{-3}\}$, $\lambda \in \{0.0, 0.1, 0.5, 1.0, 2.0, 3.0, 5.0\}$; `OrthoGrad+SGD` $\eta \in \{3\times 10^{-2}, 10^{-1}\}$.
- **Candidate B `RowClip` Pruning Rule:** Under $H_6$, `RowClip` (`c = None` vs `c = 4.0`) is selected deterministically on 3-seed `{101, 102, 103}` median `T_s99` for Nanda 1L, independently re-screened on Power 2L in Stage 4 (where Pre-LN admits smaller $c \in \{1.5, 1.75, 2.0\}$), and causally ablated across $N=5$ seeds `{101..105}` in Stage 5 alongside Frobenius-matched and unrescaled `C-Muon` controls.
- **Confirmation Integrity:** All Stage 1–3b runs remain strictly confined to screening seeds `{101, 102, 103}`; every locked configuration is frozen in Git prior to touching `{0..19}`.
