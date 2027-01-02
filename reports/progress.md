# Progress and remaining experiments

## Campaign v2 · Active Execution (`2027-01-01`)

- **Phase A (Protocol Freeze, Core Infrastructure & Pre-Run Audit) — DONE** (merged to `main` via PR #17, `5ee703f`):
  - Locked [preregistration-v2.md](preregistration-v2.md) and [runs-v2.md](runs-v2.md), reviewed in [v2_review_01_protocol.md](reviews/v2_review_01_protocol.md).
  - Implemented periodic atomic crash-recovery checkpoints (`.resume.*`), cryptographic `init_weight_sha256` / `split_indices_sha256` / `git_commit` provenance, separated wall clocks (`train`/`eval`/`mech`/`end_to_end`), `test_acc_no_rev` + `split_mode="unordered"`, `openai_postln` architecture, exact optimizer ablation switches (`kfac_pre_normalize_b`, `angular_radial_wd`, `angular_warmup_radial`, `cautious_rescale`, `row_clip_skip_pos`, `haar_correct`), fixed-frequency causal Fourier interventions, paired confirmatory statistics ([stats.py](../src/fastgrok/stats.py)), interleaved RTX 5070 timing benchmark ([benchmark_timing.py](../scripts/benchmark_timing.py)), and locked Stage 6 runner ([run_v2.py](../scripts/run_v2.py)).
  - Verified with 116 CPU tests + 20 CUDA tests + RTX 5070 timing smoke test (fixing a CUDAGraph host-copy bug in `polar_factor`), reviewed in [v2_review_02_code.md](reviews/v2_review_02_code.md).
- **Phase B (`Stage 4R` — `140 / 140` COMPLETE!):** `v2_s4r_diag` (`5/5`), `v2_s4r_nanda` (`39/39`), `v2_s4r_power` (`60/60`), and `v2_s4r_noncomm` (`36/36`) all finished with 100% verified SHA-256 pairing (`~33.6` GPU hours elapsed, \$0.00 cost), audited in [v2_review_03_stage4r.md](reviews/v2_review_03_stage4r.md).
- **Phase C (`Stage 5` — IN PROGRESS):**
  - **Completed Campaign v2 runs:** `140 / ~908` planned GPU training runs (`15.4%`; Stage 4R `100%` complete) + **`S5-02` hardware timing benchmark DONE** (`5/5` interleaved rounds, `85` timed blocks, `9m26s`, \$0.00).
  - **`S5-02` Timing Highlights ([timing.md](experiments/v2_stage5/timing.md)):**
    - *$H_{3a}$ (Algorithmic Polar Cost):* `Go-MUON` `PE5` (`48.12 ms/step`) beat exact `SVD` (`87.13 ms/step`) by **`1.811×`** under the identical GPU-resident harness (`PE3=1.900×`, `PE2=1.995×`, `PE1=2.086×`), bounded at `54°C–70°C`.
    - *$H_{3b}$ (Systems Path Isolation):* **`Muon` CUDAGraph = `10.58 ms/step` (`2.140×` faster than `22.63 ms` eager)**, eliminating Python Polar Express launch overhead and matching `AdamW` CUDAGraph (`9.93 ms/step`) within `6.5%`. Honestly reports that plain `gpu_resident_chunk_sync` gave negligible gain over `eager_reference` on `T=3` (`1.032×` Muon, `1.020×` AngularMuown, `0.857×` AdamW due to SDPA `T=3` dispatch overhead) and `torch.compile` is `unavailable` on Windows without MSVC/Triton.
  - **Running NOW:** `v2_s5_00_readout` (`42` runs on `{101..103}`, ~6.5–7.0 h ETA) testing causal `aux_lr=3e-4` readout-slingshot cure, Goldilocks `AdamW (lr=3e-4/wd=1.0, lr=1e-3/wd=0.3)`, and `Muon (lr=0.06)` on `P2L30`.
  - **Queued next:** `v2_s5_01_ablations` (`117` runs on `{101..105}`), `v2_s5_02_pe_sweep` (`25` runs), then `v2-lock-manifest.json` + `v2-pre-confirmation-lock` tag before Stage 6 (`{0..19}`).
  - **Major Positive & Negative Findings Across Stage 4R (`140/140`):**
    - *`v2_s4r_diag` (5/5):* Solved historical seed-101 `Go-MUON SVD + stock_ce` disagreement (default CUDA nondeterminism flipped 1/3 runs; `deterministic_algorithms=True` was 100% bitwise identical).
    - *`v2_s4r_nanda` (39/39):* `AngularMuown` (`640` med steps, `0/3` col, `±RowClip(4.0)` identical) and `C-Muon` (`650`, `0/3` col, `W_ver=165.4s`) beat `SOAP lr=3e-3` (`1,100`, `0/3`) and `Muon` (`1,110`, `0/3`, fastest `W_ver=161.6s`); `SOAP lr=6e-3` collapsed `3/3`; `Go-MUON` matched-WD `RowClip(4.0)` prevented seed-103 collapse (`0/3` vs `31` low evals).
    - *`v2_s4r_power` (60/60) & `v2_s4r_noncomm` (36/36) on upstream `grokfast` 2L:* Exposed architecture-driven **readout slingshots** in BOTH minibatch and full-batch modes, with frozen-feature float64 linear probes staying **`95%–100%`** accurate across all 55 collapsed runs! On $S_5$, `AngularMuown` qualified `3/3` at median `700` steps (`W_ver=322.9s`, `1/3` col) vs `Muon` `2,300` (`W_ver=353.3s`, `2/3` col); on `P2L50` & `mod_div`, `Muon` was the sole `0/3`-collapse `3/3` qualifier (`960` and `970` med steps); `Go-MUON (lr=0.04)` and all tested `AdamW` settings (`lr=1e-3/3e-3, wd=1.0/3.0`) were `DNF` `0/3` on `grokfast` 2L.
  - **Confirmation seeds `{0..19}`:** Strictly untouched (`0` runs) pending Stage 5 completion and `v2-pre-confirmation-lock`.

## 1 January 2027 · Independent review

The [January protocol](january-protocol.md) covered the original histories, selective CPU inference and publication corrections. See the [checks by run](generated/january.md), [review and remaining experiments](reviews/2027-01-01-independent.md) and [public reproduction limits](../docs/reproduction.md#reproduce-the-january-2027-audit). Omitting a seed can reverse the one-layer step comparison for A. B retained its advantage over Muon in updates, while Muon retained the lower training counter at verification. These are development results. No confirmation pair, new study training run or GPU timing was added. The audit used local CPU resources. No paid compute job or waiting period remains.

## Archived endpoint measurements on 2026-12-31

Reconstructed 269 screening runs from 101,625 observations. 171 reached the sustained threshold and 98 did not, including 1 numerical failure. 56 runs dipped below 95% after reaching 99%. See [archive and historical resource measurements](generated/archive.md).

| Recorded stage | Result files |
|---|---:|
| [stage1](experiments/stage1/experiment.md) | 1 |
| [stage2](experiments/stage2/experiment.md) | 28 |
| [stage3](experiments/stage3/experiment.md) | 101 |
| [stage4](experiments/stage4/experiment.md) | 139 |

The saved CPU evaluation covered 43 retained final models from 269 recorded runs. 20 have [pinned public weights](generated/hub.json). The remaining 23 were available locally. There were 0 models with mismatched train or held-out correct counts and 0 mismatched example decisions.

The [local endpoint check](../results/audit/endpoints.json) used PyTorch 2.11.0+cpu and 4 threads. Its elapsed counter recorded 16.27 seconds. The process reported 63.67 CPU seconds since start and 312.0 MiB resident memory at the end. These measurements exclude the separate public downloads and Fourier check. No GPU or paid compute was used for the audit. Historical costs and continuous utilization were not recorded.

## Independent verification of the screening records

The [new count checks](generated/verification.md) separate first crossings, retained intervals and the time needed to verify them. See [observation coverage](generated/monitoring.md), the [selective CPU recheck](reviews/method-fidelity.md) and [retraining requirements](reviews/record-verification.md#handoff-for-retraining).

## Evidence and next decision

The [endpoint table](generated/endpoints.md), [paired contrasts](generated/paired.md), [manuscript](paper.pdf), [explorer](../docs/index.html) and [independent review](reviews/record-verification.md) describe screening. On one layer AngularMuown led Muon at onset but had a higher median counter through verification. On half-table two-layer addition the ranking depends on whether speed means steps or seconds.

No research training is active for this audit. No confirmation runs appear in the archive. The [matrix](runs.md) lists outstanding comparisons and the [handoff](reviews/record-verification.md#handoff-for-retraining) explains where new training is necessary. A completion date, remaining device hours and cost depend on the final reference designs and timing measurements. No waiting period is scheduled.

[Earlier status and projections](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer/blob/6e787db2fc44dc035f4628dce78a4bab738daaf8/reports/progress.md) are preserved for historical context.
