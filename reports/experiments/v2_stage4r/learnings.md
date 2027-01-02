# Campaign v2 · Stage 4R Learnings

## Learning 1 (`v2_s4r_diag`): Default CUDA Nondeterminism Bifurcates `stock_ce` Collapse Outcomes

- **What we tested:** Re-ran `Go-MUON SVD + stock_ce` on seed `101` 3 times with default CUDA and 2 times with `torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8`, keeping initial weights (`831d3367c8`) and splits (`5cdc84bf1f`) cryptographically identical.
- **What we discovered:** Default CUDA runs already diverged by `~6e-5` in training loss at step `10` (due to nondeterministic GPU atomic reductions in embedding/attention backward), and on the numerically unstable `stock_ce` manifold (`tr_loss ~ 1e-7`), 1 of 3 identical runs flipped from `DNF (50 low evals, 3 collapse episodes)` to `T_s99 = 910 (0 collapses)`. Under `deterministic_algorithms=True`, both repeats were **100% bitwise identical across all 10,000 steps**.
- **Action taken:** Documented this exact causal explanation for the historical `S2-02` vs `S3-00` discrepancy, verified deterministic CUDA compatibility across Campaign v2 models/optimizers, and retained the full non-truncating v2 monitoring budget (which also exposed late post-grokking collapses at step `7,500`, past where v1 early-stopped).

## Learning 2 (`v2_s4r_nanda`): Full-Budget Monitoring Exposes Late Instability & Clarifies Clipping

- **Unrepeated `SOAP (lr=6e-3)` fails full-budget stability (`3/3` collapsed):** Removing v1's early stop revealed `43, 35, 34` post-crossing low evaluations across seeds `101–103` for `SOAP (lr=6e-3)`, whereas `SOAP (lr=3e-3)` held `0/3` collapses at median `1,100` steps (10 steps ahead of `Muon` at `1,110`, though `2.2×` slower in seconds).
- **`AngularMuown` ± `RowClip(4.0)` are trajectory-identical on Nanda 1L:** Both produced exact `[640, 710, 500]` steps (`0/3` collapses), confirming `RowClip(4.0)` never activates on Nanda 1L for `AngularMuown` and only adds ~5s overhead.
- **`Go-MUON` matched-WD clipping prevents late collapse:** At identical `wd=0.25`, removing `RowClip(4.0)` introduced `31` post-crossing collapse evaluations on seed `103` (`1/3` collapsed), whereas `RowClip(4.0)` maintained `0/3` collapses across all 15,000 steps.
- **`C-Muon` matches `AngularMuown` in steps and nearly matches `Muon` in verification time:** `C-Muon` (`650` median steps, `W_ver99 = 165.4s`, `0/3` collapses) vs `AngularMuown` (`640` steps, `W_ver99 = 172.7s`, `0/3` collapses) motivates Stage 5's `frobenius_match` vs `none` ablations before locking Candidate B.

## Learning 3 (`v2_s4r_power`): Upstream `grokfast` 2L Exposes Readout Slingshots (98–100% Linear-Probe Decodability)

- **Every-step minibatch monitoring & full-batch control reveal architecture-driven slingshots:** Even under `log1p_ce` and even in **full-batch** mode (`P2L50FB`, zero minibatch noise), `Go-MUON (lr=0.04)`, `SOAP`, `AdamW`, `Muon (FB)`, and late-horizon `AngularMuown` all suffered off-grid `<95%` collapses (`23–884` low evaluations per run) on the upstream `grokfast` normalized-skip block (`LN(x) + A(LN(x))`).
- **Frozen-feature float64 linear probe stays `98%–100%` accurate during collapse across ALL 4 optimizer families:** Whenever `test_acc` plunged as low as `6.4%`, a training-only float64 linear classifier on `final_hidden` still decoded `98%–100%` held-out accuracy (`1.00/1.00/1.00` on Go-MUON, `0.98–1.00` on AngularMuown, `0.99–1.00` on AdamW & SOAP). This proves the internal Transformer Fourier circuit stayed intact while the readout / LayerNorm interface (`aux_adamw` / final projection) suffered classic Edge-of-Stability slingshots (Thilak et al. 2022; Janati et al. 2026 §4.4) despite cancellation-resistant `log1p_ce`!
- **`RowClip(1.75)` is completely inactive on `AngularMuown` and insufficient for `Go-MUON` on `grokfast` 2L:** Across all 6 paired `P2L50`/`P2L30` runs, `AngularMuown ± RowClip(1.75)` had identical `T_f99`, `T_s99`, and `col`. On `Go-MUON`, `RowClip(1.75)` failed to prevent `36–401` slingshot drops (`0/9` sustained).
- **`Muon (PE5, lr=0.06, wd=0.10)` achieves `0/3` collapses in `BS=512`:** On `P2L50`, `Muon (lr=0.06, wd=0.10)` was the ONLY method with `3/3` qualification AND `0/3` collapses across all 11,000 updates (`T_s99=960`, fastest verification time `252.3s`), whereas `AngularMuown` qualified faster (`270` steps) but collapsed late (`3/3`) once the full 11,000-step budget ran out.
- **Periodic atomic `.resume.pt` crash recovery proved itself in production:** After a server restart during Run `[36/60]`, `run_v2.py --auto-resume` seamlessly recovered from the 3-minute-old atomic snapshot and finished Runs `36–60` cleanly with zero corrupted files.


