# Independent Adversarial Review #3 (Campaign v2 Stage 4R Closure)

**Date:** 2027-01-02  
**Scope:** Full audit of all `140 / 140` Campaign v2 Stage 4R runs (`v2_s4r_diag` 5 + `v2_s4r_nanda` 39 + `v2_s4r_power` 60 + `v2_s4r_noncomm` 36) prior to Phase C (Stage 5 ablations & timing) and Stage 6 confirmation lock.

## Audit Checks Passed
1. **Strict Archive & Confirmation Isolation:** Zero modifications to historical `results/stage1..stage4/`; confirmation seeds `{0..19}` remain `0` runs (100% untouched).
2. **100% Cryptographic Pairing Verified:** Every `(stage, regime, seed)` group certified a single unique `(init_weight_sha256, split_indices_sha256)` across all compared Track 1A configurations.
3. **Monitoring & Determinism Integrity:** Every completed run executed `steps_executed == search_budget + stability_horizon` (zero early stops), used uniform post-update full-train monitoring across both full-batch and minibatch regimes, and ran under `deterministic_algorithms=True` (after `v2_s4r_diag` proved default CUDA flipped 1/3 identical `stock_ce` runs).
4. **Honest Negative-Result Disclosure:** Full-budget every-step monitoring exposed catastrophic off-grid slingshots on the upstream `grokfast` 2L block (`LN(x) + A(LN(x))`) across `Go-MUON`, `SOAP`, `AdamW`, and late `AngularMuown`, as well as `3/3` late collapses on `SOAP (lr=6e-3)` on Nanda 1L. All negative outcomes are preserved intact.

## Methodological Gaps Identified Before Locking Stage 6 (Action Required in Stage 5)

1. **Gap 1 (Major — Fair `AdamW` Comparator for $H_1$ / $H_5$ on `grokfast` 2L):**
   - In `v2_s4r_power` and `v2_s4r_noncomm`, `AdamW` was tested at `lr ∈ {1e-3, 3e-3}` with `wd=1.0` (which entered continuous Edge-of-Stability slingshots: `404–7,512` low evals, `0/15` sustained!) and `wd=3.0` (which failed to memorize: `T_tr99=None`).
   - A skeptical reviewer will rightly ask whether `AdamW` at lower LR (`lr=3e-4, wd=1.0`) or lower WD (`lr=1e-3, wd=0.3`) avoids slingshots and qualifies cleanly!
   - **Action (`v2_s5_00_readout_stability` on `{101..103}`):** Test `AdamW (lr=3e-4, wd=1.0)` and `AdamW (lr=1e-3, wd=0.3)` across `P2L50`, `S5`, and `mod_div` before locking the Stage 6 comparator.
2. **Gap 2 (Major — Mechanistic Causal Test of Readout Slingshots on `grokfast` 2L):**
   - Across all 55 collapsed `grokfast` 2L runs, frozen-feature float64 linear probes remained `95%–100%` accurate during collapse. That generates a sharp, falsifiable mechanistic prediction: **reducing `aux_lr` (`1e-3 -> 3e-4`) on the readout/LayerNorm AdamW branch (and moderating `Go-MUON lr: 0.04 -> 0.02`) should dramatically suppress or eliminate `grokfast` 2L readout slingshots**!
   - **Action (`v2_s5_00_readout_stability` on `{101..103}`):** Test `AngularMuown (aux_lr=3e-4)` and `Go-MUON (lr=0.02, aux_lr=3e-4)` on `P2L50` (and `S5`/`mod_div` if cured) before locking Stage 6!
3. **Gap 3 (Moderate — Missing `Muon (lr=0.06, wd=0.10)` on `P2L30`):**
   - `Muon (PE5, lr=0.06, wd=0.10)` was the sole `0/3`-collapse `3/3` qualifier on `P2L50` (`960` med steps), yet `P2L30` only tested `Muon (lr=0.03)` (`2/3`, med `4,750`).
   - **Action:** Include `Muon (PE5, lr=0.06, wd=0.10)` on `P2L30` (`{101..103}`) inside `v2_s5_00_readout_stability` so `P2L30` has a symmetric strongest Muon comparator!

## Verdict
**Stage 4R approved and closed (`140/140`). Proceed to Phase C (Stage 5):** run `S5-02` interleaved hardware timing first (~12 min), then `v2_s5_00_readout_stability` (closing Gaps 1–3 on `{101..103}`), then `v2_s5_01_ablations` & `v2_s5_02_pe_sweep` (`{101..105}`), followed by deterministic `v2-lock-manifest.json` freeze before opening `{0..19}`.
