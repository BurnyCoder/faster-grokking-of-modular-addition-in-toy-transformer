# Stage 2 Learnings (`reports/experiments/stage2/learnings.md`)

**Date:** 2026-12-30  
**Scope:** Lessons learned across all 28 Stage 2 Track 1A/1B baseline and control runs on Nanda 1L $p=113$ (30% split, `seed=101`) plus Adversarial Review #4 findings.

---

## 1. Never Strawman Baselines: Goldilocks Tuning & Honest Diagnosis
- Canonical `AdamW (lr=1e-3, wd=1.0)` and `(lr=1e-3, wd=3.0)` both DNF'd at `15,000` steps (`0.35%` test acc). Testing `lr=3e-3, wd=3.0` immediately unlocked **`T_sustained_99 = 3,100` (`34.53 s`, `100.0%`, `0` collapses)**—and adding `RowClip (c=4.0)` cut steps `21.0%` (`2,450`) and wall-clock `19.2%` (`27.91 s`)!
- Symmetric Rev. 3 `Muon (PolarExp-5, lr=0.04, wd=0.2, aux=4e-3)` achieved **`T_s99 = 2,200` (`59.59 s`, `0` collapses)**—`3.00×` faster in steps and `2.74×` faster in wall-clock than Janati's `NS-5 (lr=0.02, wd=0.1, aux=1e-3)` (`6,600` steps / `163.30 s`; note both LR/WD and polar method changed simultaneously).
- Raising `AdamW` `wd` to `5.0` triggered `92` collapsed eval steps (`12` distinct episodes, `T_f99 = 1,840`, `T_s99 = DNF`), **yet its `float64` linear probe at step `2,849` scored `100.00%`** with `(k,k)` share `98.1%–99.4%`—diagnosing **periodic high-WD slingshot / readout-scale oscillation with an intact internal circuit** (unlike `Lion + RowClip c=2.0, wd=0`, where the probe fell to `83.89%`).
- Giving [`Grokfast-EMA`](https://arxiv.org/abs/2405.20233) (`alpha=0.98, lamb=2.0`) and `GradNorm` the exact same Goldilocks `lr=3e-3, wd=3.0` slowed down well-tuned `AdamW` (`3,100` → `DNF` with `65.4%` single-frequency lock-in `N_eff=1.03` for Grokfast, and `6,200` for GradNorm).

## 2. Mechanistic & Experimental Surprises Shaping Stage 3–6
1. **Common-Mode Logit Drift Metric Upgrade (Review #4 C3):** Under `Go-MUON (Exact SVD) + stock fp32 CE`, uncentered `(k,k)` power share fell `10×` (`52.4% → 5.1%`) even while `test_acc` remained `99.1%–99.9%` through step `5,510` (`T_s99 = 510`). We upgraded `src/fastgrok/metrics.py::compute_fourier_diagnostics()` to directly log softmax-invariant `centered_family_power_share` and `common_mode_power_share` from Stage 3 onward, and will test late collapse in Stage 6's 50k-step $H_2$ run.
2. **Matched-Window `RowClip` Reality Check (Review #4 C2 & Minor #6):** On `Go-MUON (PolarExp-5)`, `RowClip (c=4.0)` actively halved max decoder row norm (`7.73 → 4.00`), delayed onset (`T_f99: 630 → 1,460`), and gave no steady-state dip improvement in `[2,000..10,000]` (`13/161` vs `10/161`). Because `Muon PE5` reaches max decoder row norm `8.86`, Stage 3 Candidate B will screen `c ∈ {4.0, 6.0, 8.0, None}` rather than fixing `c=4.0`.
3. **Why Stage 3 (`Candidate B` + Remaining Fair Baselines) Is Pivotal:**
   - Curvature-free `Muon (PolarExp-5)` already reached **`T_s99 = 2,200` (`100.0%`, `0` collapses, `26.26 ms/step`)** without `RowClip`. Screening `{Muon, NorMuon, MuonHyperball, AngularMuown, Unscaled C-Muon}` + `RowClip` + `log1p`-CE (alongside the missing `SOAP`/`Lion`/`OrthoGrad+StableMax`/`EGD-RSVD` grid points from Review #4 M2) on `{101, 102, 103}` will deterministically identify the fastest, rock-solid strict `T_sustained_99` winner!
