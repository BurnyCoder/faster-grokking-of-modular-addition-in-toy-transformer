# Experimental Run Matrix (`reports/runs.md`)

**Last Updated:** 2026-12-30  
**Hardware:** Local NVIDIA GeForce RTX 5070 Laptop GPU (8,151 MiB VRAM, Blackwell `sm_120`, CUDA 13.4), AMD Ryzen 7 260, 31.3 GB System RAM.  
**Cloud / Compute Cost:** \$0.00 (100% local GPU).

---

## Overall Status Summary

- **Current Phase:** Stage 0 — Project Initialization, Preregistration & Pre-Code Review
- **Completed Runs:** 0 / 7 stages (0 training runs executed yet; preregistration pushed prior to any results)
- **Active Run:** Setting up `uv` virtual environment and CUDA PyTorch + `Emerging-Optimizers`
- **Next Planned Run:** Stage 1 (`S1-01`: Single-seed Candidate A `GO-MUON + Polar Express + log1p-CE + RowClip` on Nanda 1L $p=113$ 30%) after code implementation, unit tests, and Code Review #2
- **Estimated Total Time Remaining:** ~3.5–5.5 hours of RTX 5070 GPU compute across all 7 stages + ~1.5 hours for paper, visuals, GH Pages UI, and audits.

---

## Planned Run Matrix & Exact Configuration Differences

| Run ID | Stage | Track | Benchmark / Task | Model | Optimizer & Key Interventions | Loss | Batch / Split | Seeds | Budget (Steps) | Exact Difference vs. Prior / Baseline | Status | Est. Time | Est. VRAM / RAM |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| `S1-01` | 1 | 1A | Mod-Add $p=113$ | Nanda 1L (`d=128, 4H, ReLU, no-LN`) | **Candidate A:** GO-MUON ($K=4$, Polar Express 5) + Per-Row $\ell_2$ Clip + `OrthoGrad` interface | `log1p`-CE | Full-batch, 30% | 1 (`seed=0`) | 5,000 | First end-to-end single-seed test of primary Candidate A | Planned | ~2 min | <0.6 GB / ~1.5 GB |
| `S2-01` | 2 | Ctrl | Random-Label $p=113$ | Nanda 1L | Candidate A on shuffled targets | `log1p`-CE | Full-batch, 30% | 1 (`seed=0`) | 2,000 | Anti-leakage negative control (must stay at ~0.9% test acc) | Planned | <1 min | <0.6 GB / ~1.5 GB |
| `S2-02` | 2 | 1A | Mod-Add $p=113$ | Nanda 1L | **Lion + Per-Row $\ell_2$ Clip** (`cliptogrok`, `wd=0`) | `log1p`-CE | Full-batch, 30% | 1 (`seed=0`) | 10,000 | SoTA baseline: elementwise sign + per-row clip | Planned | ~1 min | <0.5 GB / ~1.5 GB |
| `S2-03` | 2 | 1A | Mod-Add $p=113$ | Nanda 1L | **GO-MUON (Vanilla Exact SVD)** (Che 2026) | Stock fp32 CE | Full-batch, 30% | 1 (`seed=0`) | 10,000 | SoTA baseline: exact SVD + stock CE (tests collapse) | Planned | ~3 min | <0.6 GB / ~1.5 GB |
| `S2-04` | 2 | 1A | Mod-Add $p=113$ | Nanda 1L | **Muon (NS-5)** & **Lean5 (no spec scale)** (`2607.20512`, `2608.07436`) | `log1p`-CE | Full-batch, 30% | 1 (`seed=0`) | 20,000 | SoTA baseline: first-order orthogonalized momentum | Planned | ~3 min | <0.5 GB / ~1.5 GB |
| `S2-05` | 2 | 1A | Mod-Add $p=113$ | Nanda 1L | **OrthoGrad + AdamW** & **OrthoGrad + SGD** (`2501.04697`) | `log1p`-CE | Full-batch, 30% | 1 (`seed=0`) | 20,000 | SoTA baseline: radial NLM projection (`wd=0`) | Planned | ~3 min | <0.5 GB / ~1.5 GB |
| `S2-06` | 2 | 1B | Mod-Add $p=113$ | Nanda 1L | **StableMax + AdamW** (`2501.04697`, `wd=0`) | `StableMax` | Full-batch, 30% | 1 (`seed=0`) | 20,000 | SoTA baseline: Softmax-Collapse-free loss | Planned | ~2 min | <0.5 GB / ~1.5 GB |
| `S2-07` | 2 | 1A | Mod-Add $p=113$ | Nanda 1L | **Grokfast-EMA** + AdamW (`2405.20233`, $\alpha=0.98, \lambda=2$) | `log1p`-CE | Full-batch, 30% | 1 (`seed=0`) | 20,000 | SoTA baseline: slow-gradient low-pass filter | Planned | ~2 min | <0.5 GB / ~1.5 GB |
| `S2-08` | 2 | 1A | Mod-Add $p=113$ | Nanda 1L | **EGD-RSVD** ($r=36$, `2510.04930`) + AdamW | `log1p`-CE | Full-batch, 30% | 1 (`seed=0`) | 20,000 | SoTA baseline: randomized SVD gradient whitening | Planned | ~4 min | <0.6 GB / ~1.5 GB |
| `S2-09` | 2 | 1A | Mod-Add $p=113$ | Nanda 1L | **Goldilocks-Tuned AdamW** (screened $\lambda \in \{0.1, 1, 3, 5\}$) | `log1p`-CE | Full-batch, 30% | 1 (`seed=0`) | 30,000 | Canonical fair baseline (never weak `wd=0.01`) | Planned | ~4 min | <0.5 GB / ~1.5 GB |
| `S3-01` | 3 | 1A | Mod-Add $p=113$ | Nanda 1L | **Candidate B1:** Muon (Polar Express) + RowClip + OrthoGrad | `log1p`-CE | Full-batch, 30% | 1 (`seed=0`) | 10,000 | Curvature-free matrix-sign + per-row clip | Planned | ~2 min | <0.5 GB / ~1.5 GB |
| `S3-02` | 3 | 1A | Mod-Add $p=113$ | Nanda 1L | **Candidate B2:** NorMuon (`AdaptiveMuon`) + RowClip | `log1p`-CE | Full-batch, 30% | 1 (`seed=0`) | 10,000 | Adds post-NS5 per-neuron normalization (`2510.05491`) | Planned | ~2 min | <0.5 GB / ~1.5 GB |
| `S3-03` | 3 | 1A | Mod-Add $p=113$ | Nanda 1L | **Candidate B3:** `MuonHyperball` & `AngularMuown` | `log1p`-CE | Full-batch, 30% | 1 (`seed=0`) | 10,000 | Manifold-retracted spectral updates (`2606.23637`) | Planned | ~3 min | <0.5 GB / ~1.5 GB |
| `S3-04` | 3 | 1A | Mod-Add $p=113$ | Nanda 1L | **Candidate B4:** Unscaled `C-Muon` + RowClip + `Grokfast-EMA` | `log1p`-CE | Full-batch, 30% | 1 (`seed=0`) | 10,000 | Tests unscaled Cautious mask (`2411.16085`) + slow filter | Planned | ~2 min | <0.5 GB / ~1.5 GB |
| `S3-05` | 3 | 1B | Mod-Add $p=113$ | Nanda 1L | Top Candidate + `StableMax` / `Harmonic Loss` / `R2G` (no target leak) | Alt Losses | Full-batch, 30% | 1 (`seed=0`) | 10,000 | Tests loss-geometry synergy on frozen architecture | Planned | ~5 min | <0.6 GB / ~1.5 GB |
| `S4-01` | 4 | 1A | Mod-Add $p=97$ | Power 2L (`d=128, 4H, GELU, Pre-LN`) | Top Candidates vs. `Lion+Clip` (`570` ref), `Grokfast`, `Muon`, `AdamW` | `log1p`-CE | BS=512 & Full, 50% & 30% | 1–3 seeds | 20,000 | Co-primary Power 2L benchmark & direct `cliptogrok` check | Planned | ~15 min | <0.7 GB / ~1.8 GB |
| `S4-02` | 4 | Ctrl | $S_5$ & Mod-Div $p=97$ | Power 2L & Nanda 1L | Top Candidates vs. `Lion+Clip`, `AdamW`, Track 2 Spherical | `log1p`-CE | BS=960 (50%) & Full (30%) | 3 seeds | 25,000 | Non-commutative negative controls (`2603.05228`, `cliptogrok`) | Planned | ~20 min | <0.7 GB / ~1.8 GB |
| `S4-03` | 4 | 2/Ctrl | Mod-Add $p=113$ | Track 2 (`1/16` init + norm readout) & Random-Ortho Ctrl | Top Candidate + `1/16` init / norm readout; Random-Ortho control | `log1p`-CE | Full-batch, 30% | 3 seeds | 10,000 | Tests Track 2 init-scale (`2611.03156`) & noise control | Planned | ~8 min | <0.6 GB / ~1.5 GB |
| `S5-01` | 5 | Abl | Mod-Add $p=113$ & $p=97$ | Nanda 1L & Power 2L | Component-by-component causal ablations of Candidate A & B | `log1p` vs stock CE | Full-batch & BS=512 | 3 seeds | 10,000 | Isolates exact causal gain of every component + collapse cure | Planned | ~15 min | <0.6 GB / ~1.5 GB |
| `S5-02` | 5 | Abl | Mod-Add $p=113$ | Nanda 1L | Polar Express $K \in \{1, 2, 3, 5\}$ speed–stability frontier + Systems (`eager` vs `GPU-res` vs `compile` vs `CUDAGraph`) | `log1p`-CE | Full-batch, 30% | 3 seeds | 10,000 | Maps step-stability frontier (`2607.20512`) & wall-clock speedup | Planned | ~12 min | <0.6 GB / ~1.5 GB |
| `S6-01` | 6 | Conf | Mod-Add $p=113$ | Nanda 1L | **Paired 10-Seed Confirmation** of Top 6 Methods (`seeds 0..9`) | Matched | Full-batch, 30% | **10 seeds** | 25,000 | Confirmatory statistical comparison (Wilcoxon, Holm, 95% CI) | Planned | ~35 min | <0.6 GB / ~1.5 GB |
| `S6-02` | 6 | Conf | Mod-Add $p=97$ & $S_5$ | Power 2L | **Paired 10-Seed Confirmation** of Top 6 Methods (`seeds 0..9`) + 2D $(\eta, \lambda/c)$ & split-fraction ($0.25$–$0.50$) sweeps | Matched | BS=512 (50% & 30%) & $S_5$ | **10 seeds** | 15,000 | Confirmatory statistical comparison + sensitivity heatmaps | Planned | ~45 min | <0.7 GB / ~1.8 GB |
| `S7-01` | 7 | Alt | Mod-Add $p=113$ & $p=97$ | Nanda 1L & Power 2L | Alternative optimizers (`SOAP`, `Scion`, `PSGD` from `Emerging-Optimizers`) if warranted | `log1p`-CE | Full-batch & BS=512 | 3–10 seeds | 15,000 | Completes SoTA coverage across second-order & LMO families | Planned | ~25 min | <0.7 GB / ~1.8 GB |
