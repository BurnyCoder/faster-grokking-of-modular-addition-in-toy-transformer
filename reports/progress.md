# Progress and remaining experiments

## Campaign v2 · Active Execution (`2027-01-01`)

- **Phase A (Protocol Freeze, Core Infrastructure & Pre-Run Audit) — DONE** (merged to `main` via PR #17, `5ee703f`):
  - Locked [preregistration-v2.md](preregistration-v2.md) and [runs-v2.md](runs-v2.md), reviewed in [v2_review_01_protocol.md](reviews/v2_review_01_protocol.md).
  - Implemented periodic atomic crash-recovery checkpoints (`.resume.*`), cryptographic `init_weight_sha256` / `split_indices_sha256` / `git_commit` provenance, separated wall clocks (`train`/`eval`/`mech`/`end_to_end`), `test_acc_no_rev` + `split_mode="unordered"`, `openai_postln` architecture, exact optimizer ablation switches (`kfac_pre_normalize_b`, `angular_radial_wd`, `angular_warmup_radial`, `cautious_rescale`, `row_clip_skip_pos`, `haar_correct`), fixed-frequency causal Fourier interventions, paired confirmatory statistics ([stats.py](../src/fastgrok/stats.py)), interleaved RTX 5070 timing benchmark ([benchmark_timing.py](../scripts/benchmark_timing.py)), and locked Stage 6 runner ([run_v2.py](../scripts/run_v2.py)).
  - Verified with 116 CPU tests + 20 CUDA tests + RTX 5070 timing smoke test (fixing a CUDAGraph host-copy bug in `polar_factor`), reviewed in [v2_review_02_code.md](reviews/v2_review_02_code.md).
- **Phase B (`v2_s4r_diag` 5/5 DONE; `v2_s4r_nanda` 39/39 DONE; `v2_s4r_power` 27/60 RUNNING)** on local NVIDIA GeForce RTX 5070 Laptop GPU (`8,151 MiB` VRAM, TF32 disabled, \$0.00 cost), streaming live to `http://127.0.0.1:8777`.
  - **Live Hardware Telemetry (`2027-01-01 18:08`):** GPU util `40%`, GPU VRAM `3,401 / 8,151 MiB` (`41.7%` system-wide; training process peak `168–255 MiB` = `2.1–3.1%` of 8 GiB VRAM), GPU temp `64 °C`, SM clock `2,790 MHz`, power `38.9 W`; Host CPU `46.1%`; System RAM `22.40 / 31.31 GiB` (`71.5%` system-wide; training process `~0.29–2.19 GiB` = `0.9–7.0%`).
  - **Completed Campaign v2 runs:** `71 / ~866` planned (~`8.2%` of v2 GPU runs; Phase A engineering `100%` complete; `15.3` GPU hours elapsed).
  - **Currently running:** `v2_s4r_power` Run `28 / 60` (`V2-S4R-P2L50_base_soap_lr3e3_wd10_s103`), ~`7.5` hours remaining for the remaining 33 runs of `v2_s4r_power` (`P2L50` tail, `P2L30` 18 runs, `P2L50FB` 12 runs).
  - **Major Positive & Negative Findings So Far:**
    - *`v2_s4r_diag` (5/5):* Solved historical seed-101 `Go-MUON SVD + stock_ce` disagreement (default CUDA nondeterminism flipped 1/3 runs from `DNF/50 col` to `T_s99=910/0 col`; `deterministic_algorithms=True` was 100% bitwise identical).
    - *`v2_s4r_nanda` (39/39):* `AngularMuown` (`640` med steps, `0/3` col, `±RowClip(4.0)` identical) and `C-Muon` (`650`, `0/3` col, `W_ver=165.4s`) beat `SOAP lr=3e-3` (`1,100`, `0/3`) and `Muon` (`1,110`, `0/3`, fastest `W_ver=161.6s`); `SOAP lr=6e-3` collapsed `3/3`; `Go-MUON` matched-WD `RowClip(4.0)` prevented seed-103 collapse (`0/3` vs `31` low evals).
    - *`v2_s4r_power` (`P2L50` upstream `grokfast` 2L block, 27/30 done):* Corrected every-step minibatch monitoring uncovered massive **off-grid minibatch slingshot collapses** that were invisible in v1! `Go-MUON` (`T_f99=150`, `DNF` 3/3, `col=[36,53,350]` clipped / `[23,53,363]` unclipped), `SOAP` (`col=[873,884]`), and `AdamW` (`col=[561,404]`) all failed sustained 99%. `AngularMuown` (`±RowClip(1.75)` identical) qualified `3/3` at median `T_s99=270` (`[240,270,1520]`) but suffered late post-verification drops (`col=[4,17,195]`). **`Muon (PE5, lr=0.06, wd=0.10)`** is the **only** zero-collapse 3/3 qualifier so far (`T_s99=[620,960,2600]`, med `960`, `W_ver=252.3s`, **`0/3` collapses**).
  - **Confirmation seeds `{0..19}`:** Strictly untouched (`0` runs) pending Stage 4R + Stage 5 completion and `v2-pre-confirmation-lock`.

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
