# Stage 4 Learnings (`reports/experiments/stage4/learnings.md`)

**Date:** 2026-12-31 (Paused cleanly at `139 / 162` Stage 4 runs; `269` official runs total across Stages 1–4)

## 1. Calm Interface (`aux_lr=1e-3`) Is Essential Under Pre-LN Minibatch Noise
- **Issue:** Transferring Nanda 1L's full-batch `aux_lr=4e-3` directly onto Pre-LN Power 2L (`50% BS=512`) caused `AngularMuown` (`wd=0.50`) to cross `>99%` by step `300` and then suffer `102` collapsed eval steps (while the training-only `float64` linear probe on hidden states scored `99.96%`, proving intact internal representations with readout-head instability).
- **Fix & Result:** Lowering the auxiliary embedding/readout AdamW learning rate symmetrically to `aux_lr=1e-3` across all spectral and K-FAC families completely eliminated collapse (`0/3` collapses across `Cand A`, `Cand B`, `Muon`, and `C-Muon` on Power 2L `50% BS=512`, `Mod-Div`, and `$S_5$`), dropping **Cand B `[Ours]`** (`AngularMuown+PE5`) to **`260` steps / `11.56 s`** and **Cand A `[Ours]`** (`Go-MUON+PE5+Clip1.75`) to **`160` steps / `24.01 s`**.

## 2. Pre-LN Unlocks Causal `Go-MUON × RowClip (c=1.75)` Synergy
- On unnormalized Nanda 1L `p=113`, tight `RowClip` ($c \le 2.5$) capped accuracy (`87.45%`) because bias-free no-LN networks need larger row norms (`c=4.0`), leaving **Cand A `[Ours]`** behind `Muon` (`1,440` vs. `1,190`).
- On Pre-LN Power 2L `p=97` (`50% BS=512`), LayerNorm makes the hidden representation scale-invariant, so `RowClip (c=1.75, init_norm=None, row_clip_1d=False)` paired causally with `Go-MUON` cuts median `T_s99` by **`11.06×`** (`1,770` with `1/3` collapse without clipping $\to$ **`160` steps**, `0/3` collapses with clipping — beating even Track 2 published `Clip to Grok` `570` by `3.56×` *without* sphere initialization!).
- By contrast, adding `RowClip (c=1.75)` to `AngularMuown (wd=0.25)` produced **bit-identical** `T_s99 = 270` (`s101`), demonstrating that oblique-manifold row normalization + radial Adam naturally keeps row norms bounded (confirming $H_6$ pruning).

## 3. Smooth Angular Decay $\kappa_t$ Protects Harder Low-Data Minibatches (`30% BS=512`)
- On the paused partial `30% BS=512` split (`s101/s102`), constant-LR `AdamW` collapsed (`3/3`, `21` collapse steps), constant-LR `Muon PE5` (`4,950 / DNF`), `Unscaled C-Muon` (`DNF / DNF`, `1` collapse), and `Cand A` (`T_f99 = 480 / 440`, `T_s99 = 5,150 / 4,100`, `4 / 0` collapses) all experienced minibatch noise ripples.
- **Cand B `[Ours]` (`AngularMuown+PE5`)** achieved **`1,520 / 1,130` (`67.53 s / 46.22 s`, `0/2` collapses)** because its explicit angular step-size decay $\kappa_t = (1 + c(t - t_w)_+)^{-1}$ cools equilibrium step size post-memorization — motivating our Stage 5 $H_6$ causal dissection separating oblique manifold geometry from $\kappa_t$ step-size decay.

## 4. Non-Commutative Generality ($H_5$) & Rigid Spherical Control Falsification
- Both **Cand A `[Ours]`** and **Cand B `[Ours]`** generalized seamlessly to non-commutative **Mod-Div $\bmod 97$** (`190` / `380` vs. `Muon` `760`, `Lion+Clip` `6,000`, `AdamW` `3/3` collapsed) and non-abelian **$S_5$** (`400` / `550` vs. `Muon` `2,250`, `Lion+Clip` `10,150`, `AdamW` `3/3` collapsed) with **`0/3` collapses**.
- The Track 2 **Rigid Spherical residual negative control (`Yildirim 2603.05228`)** failed on `2/3` $S_5$ seeds (`3,350 / DNF / DNF` $\to$ median **`DNF`**), confirming $H_5$ while honestly documenting that 1/3 2-layer seeds did grok slowly at `3,350`.

## 5. Honest Negative Results in Track 2 Matched-Init Audits
- **Track 2B (`1/16` embed init + normalized cosine readout, `Hampton 2611.03156`):** Matched `Muon PE5 [Prior]` hit **`60 / 60 / 60` (`1.69 s`)** and `Unscaled C-Muon [Ours]` hit **`90` (`2.82 s`)** (beating Hampton's `AdamW wd=0` at `190` / `2.43 s` by `3.17×`), **but** `AdamW (wd=1.0)` and `AngularMuown (wd=0.50, aux_wd=1.0)` suffered massive post-crossing collapse (`504` and `301` collapse steps $\to$ `DNF`) because strong weight decay fights unit-norm normalized readout geometry.
- **Track 2A (`project_to_sphere 1.75`, `cliptogrok`):** Verbatim `Lion+RowClip (wd=0, clip1d=True)` reproduced fast onset (`T_f99 = 500 / 470 / 600`) with head-norm ripples (`T_s99 = DNF / 470 / DNF`), while matched **Cand A `[Ours]`** hit **`190 / 190 / 190` (`17.93 s`, `0/3` col)**. However, inflating initial weights to `1.75` *hurt* no-clip `AngularMuown` (`260 \to 1,030`) and `Muon` (`650 \to 3,550`).

## 6. Statistical Hygiene Catch: Even-$N$ Censored Medians
- While auditing the partial `n=2` `30% BS=512` runs, we caught that `np.median([4950, 10001])` yielded a deceptive finite midpoint `7,476` for `[4950, DNF]`. Fixed `scripts/regenerate_all.py` permanently so whenever $\ge 50\%$ of runs are `DNF` (`dnf_n * 2 >= n`), median `T_s99` and `W_s99` strictly report **`DNF`**.
