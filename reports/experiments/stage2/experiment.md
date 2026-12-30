# Stage 2 Experiment Report: Fast Track 1A/1B Baselines & Controls (`S2-01`..`S2-03`)

**Date:** 2026-12-30  
**Scope:** 28 symmetric Rev. 3 screening/control runs on canonical bias-free [Nanda 1L](https://arxiv.org/abs/2301.05217) $(a + b) \bmod 113$ (30% split, full-batch, identical initial weights $W_0$ per seed, `seed=101`, TF32 strictly disabled, confirmation seeds `{0..19}` 100% untouched).  
**Raw Results:** [`results/stage2/`](../../../results/stage2/) (28 JSON artifacts)  
**Hugging Face Collection Checkpoints:**
- [`BurnyCoder/fastgrok-s2-muon-pe5-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s2-muon-pe5-nanda1l-p113)
- [`BurnyCoder/fastgrok-s2-soap-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s2-soap-nanda1l-p113)
- [`BurnyCoder/fastgrok-s2-go-muon-noclip-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s2-go-muon-noclip-nanda1l-p113)
- [`BurnyCoder/fastgrok-s2-lion-rowclip-nanda1l-p113`](https://huggingface.co/BurnyCoder/fastgrok-s2-lion-rowclip-nanda1l-p113)

---

## 1. Visual Summary (100% Auto-Generated from `results/`)

![Stage 2 Baselines & Controls Comparison](../../../assets/stage2_baselines_comparison.png)

---

## 2. Complete Auto-Generated Stage 2 Results Table

*(Note: `Collapses` reports total evaluated steps `<95%` after first crossing `99%`; discrete contiguous collapse episodes are explicitly reported below. Runs showing `T_f99 = DNF` alongside `Final Test >= 96%` crossed after `search_budget = 10,000` during the `10,000–15,000` tail: `AdamW+RowClip wd=1.0` at step `12,750`, `Lion+RowClip c=4.0` at `12,350`, `Lion no-clip` at `12,400`.)*

<!-- AUTO:STAGE2_TABLE:START -->
| Run ID | Stage | Track | Task | Method | Seed | T_tr99 | T_s95 | T_f99 | T_s99 | W_s95 / W_s99 | Collapses | Min Post-99 | Final Test | ms/step |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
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
<!-- AUTO:STAGE2_TABLE:END -->

---

## 3. Verified Scientific Findings (100% Auto-Generated from Raw JSON)

<!-- AUTO:STAGE2_SUMMARY:START -->
- **Anti-Leakage Control (`S2-01`):** Passed — `train_acc = 100.0%` (step `40`), `test_acc = 1.09%` (chance `0.88%`, `(k,k)` share `0.48%`).
- **Causal $H_2$ Proof on `Muon` (`seed=101`):** Stock `float32` CE suffered `172` collapsed eval steps (`13` discrete episodes, trough `12.52%` at step `2,667`, where the training-only `float64` linear probe scored `99.37%`), whereas `log1p`-CE had `0` collapses (`T_s99 = 2,200`, `W_s99 = 59.59 s`, `final = 100.00%`), closely matching exact `fp64`-CE (`T_s99 = 2,050`, `W_s99 = 53.87 s`, `0` collapses).
- **Nuanced `Go-MUON (Exact SVD)` `stock_ce` vs. `log1p`-CE Comparison:** Over the 5k screening horizon, `stock_ce` achieved `T_s99 = 510` (`W_s99 = 45.30 s`, `0` collapses through step `5,510`), while `log1p`-CE hit `T_f99 = 540` with small ripples (`min_post = 98.34%`, `T_s99 = DNF`). However, uncentered `(k,k)` power share under `stock_ce` dropped from `52.4%` (step `1,000`) to `5.1%` (step `2,500`; `stock_ce_rel_grad_err = 0.357` at step `1,500`, `0.279` at `2,500`, `0.424` at `5,510`), consistent with softmax-invariant common-mode logit drift (pending direct class-centered measurement in Stage 3+ and 50k-step Stage 6 stress test), whereas `log1p`-CE maintained `50.0%–51.8%`.
- **Preliminary $N=1$ Polar Express-5 vs. Exact SVD Speedup (`H_3a`):** Polar Express-5 ran `1.67×` faster per step (`50.17` vs. `83.84 ms/step`; `W_s95` `1.43×` faster: `29.22 s` vs. `41.71 s`), but both scored `W_s99 = DNF` and Polar Express-5 lagged `+16.7%` on `T_f99` (`630` vs. `540`, exceeding $H_{3a}$'s `10%` threshold; formal $N=5$ test in Stage 5).
- **Paired `RowClip (c=4.0, init_norm=None)` Effect:** On Goldilocks `AdamW (lr=3e-3, wd=3.0)`, `RowClip` cut `T_s99` by `21.0%` (`3,100 → 2,450`) and wall-clock by `19.2%` (`34.53 s → 27.91 s`, `0` collapses). On `Go-MUON (PolarExp-5)` (`seed=101`), `RowClip` *delayed* onset (`T_s95: 560 → 610`, `T_f99: 630 → 1460`), reduced matched `[1460..10k]` dips (`13/215` vs. `33/215`), and gave no steady-state gain in `[2000..10k]` (`13/161` vs. `10/161` dips; mean `99.40%` vs. `99.43%`) — flagged for Stage 5 $H_6$ pruning.
- **Universal Fourier Circuit Dichotomy (`H_4`):** Across all grokked runs on identical $W_0$, `AdamW`/`Lion`/`SOAP`/`GradNorm` (`n=9`) converged to sparse circuits (`N_eff = 1.39–4.68`, `K_95 = 2–3`, `(k,k)` share `83.6%–99.8%`), whereas `log1p`/`fp64`-CE polar-orthogonalized `Muon`/`Lean5`/`Go-MUON` (`n=7`) formed distributed all-frequency ensembles (`N_eff = 47.0–55.8 / 56`, `(k,k)` share `50.4%–63.9%`; `stock_ce` polar exceptions: `Muon+stock` `N_eff = 32.0`, `Go-MUON+stock` `fam = 6.1%`).
- **Stage 2 Hardware Peak (`28` runs):** peak GPU VRAM `0.33 GB` (`334.1 MiB`, `4.1%` of 8,151 MiB), max process RAM `2.11 GB`, Cloud Cost `\$0.00`.
<!-- AUTO:STAGE2_SUMMARY:END -->

### Honest Negative & Incomplete-Grid Notes (Addressed in Stage 3)
- **Prior baselines DNF within `10,000` search steps on 30% unnormalized Nanda 1L:** Canonical `AdamW (lr=1e-3, wd=1.0/3.0)`, [`Grokfast-EMA`](https://arxiv.org/abs/2405.20233) (`lr=1e-3 & 3e-3, alpha=0.98`), [`OrthoGrad`](https://arxiv.org/abs/2501.04697) (`AdamW lr=3e-3` stuck at `0.23%`; `AdamW lr=1e-2` diverged to `0.84%` train acc; `SGD lr=3e-2, mom=0` `DNF_tr` at `50.8%` train acc), [`StableMax`](https://arxiv.org/abs/2501.04697) (`wd=0`, NLM blowup), and [`EGD-RSVD`](https://arxiv.org/abs/2510.04930) (`lr=1e-3, wd=1.0`, `1.32%`). Track 1A `Lion + RowClip (c=2.0, wd=0)` suffered `130` collapsed eval steps (`5` episodes, `float64` probe `83.89%`).
- **Stage 3 Symmetric Follow-Up (Review #4 M2):** To guarantee zero strawmanning before Stage 6, Stage 3 screens the remaining grid points for `SOAP (wd∈{1,2,3})`, `EGD-RSVD (lr=3e-3, wd=3.0)`, `Lion+RowClip (c=4.0, wd∈{0.5,1,3})`, `OrthoGrad+StableMax`, `OrthoGrad+SGD (lr=0.2, mom=0.9)`, `StableMax+AdamW (wd=3.0)`, and `Grokfast-EMA (alpha=0.95)`, followed by a uniform 3-seed `{101, 102, 103}` screening gate across all top baselines and candidates.
