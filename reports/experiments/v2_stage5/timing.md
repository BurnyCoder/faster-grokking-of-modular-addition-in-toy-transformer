# Campaign v2 Stage 5: Interleaved Hardware Timing Report (`S5-02`, $H_{3a}$ & $H_{3b}$)

**Date:** 2027-01-02  
**Raw Artifact:** [S5-02_hardware_timing.json](../../../results/v2/timing/S5-02_hardware_timing.json)  
**Benchmark Harness:** [benchmark_timing.py](../../../scripts/benchmark_timing.py)  
**Hardware & Software:** NVIDIA GeForce RTX 5070 Laptop GPU (8,151 MiB VRAM), PyTorch `2.11.0+cu128`, CUDA `12.8`, TF32 disabled (`allow_tf32=False`), 5 interleaved rounds with rotating arm order (`200` timed steps + `10` warmup steps per block, `sync_chunk=50`), benchmark workload `Nanda 1L` (`p=113`, 30% full-batch `B=3,830`, `T=3`, `log1p_ce`).  
**Thermal & Power Telemetry (`nvidia-smi`):** GPU temp `54°C–70°C`, SM clock `2,265–2,820 MHz`, power `31.3–60.0 W` across all 85 timed blocks (no thermal runaway).

---

## Executive Summary

1. **$H_{3a}$ (Algorithmic Polar Speedup on `Go-MUON`) — Strongly Confirmed (`1.81×–2.09×`):**  
   Holding the GPU-resident `Go-MUON` harness fixed, replacing exact `torch.linalg.svd` (`87.128 ms/step`, plus a `19.58s` first-call cuSOLVER JIT warmup) with 5-step Polar Express (`PE5`) cuts steady-state step time to **`48.115 ms/step`** (**`1.811×`** speedup). Reducing PE steps further yields `45.867 ms/step` (`PE3`, **`1.900×`**), `43.663 ms/step` (`PE2`, **`1.995×`**), and `41.760 ms/step` (`PE1`, **`2.086×`**), leaving an ~`40 ms/step` K-FAC eigendecomposition/hook floor (`~1.58 ms` per PE iteration).
2. **$H_{3b}$ (Systems Path Isolation) — Nuanced Positive + Honest Negative:**  
   - **Major Positive (`Muon` CUDAGraph = `2.140×`):** For `Muon (PE5)`, Python kernel-dispatch overhead over 5 sequential Polar Express iterations dominates (`22.632 ms/step` eager, `21.936 ms/step` resident chunk-sync). Capturing the step in a **CUDA Graph** slashes `Muon` steady-state time to **`10.576 ms/step`** (`±0.080 ms`, warmup `0.123s`, **`2.140×`** faster than eager and **`2.074×`** faster than chunk-sync resident), bringing `Muon`'s per-step hardware cost within `6.5%` of CUDAGraph `AdamW` (`9.926 ms/step`)!
   - **Honest Negative / Nuance (`gpu_resident_chunk_sync` vs `eager_reference` on `T=3`):** Moving the tiny `3,830 × 3` full-batch tensor onto GPU without CUDA Graphs yields negligible gain for `Muon` (`1.032×`) and `AngularMuown` (`1.020×`), and is slightly *slower* for `AdamW` (`11.362` vs `9.739 ms/step`, `0.857×`). Comparing `gpu_resident_step_sync` (`13.684 ms`) vs `gpu_resident_chunk_sync` (`11.362 ms`) confirms chunked synchronization saves `2.32 ms/step` (`1.204×`), and CUDAGraph saves another `1.44 ms/step` (`9.926 ms`, `1.145×` over chunk-sync); however, `NandaTransformer`'s `F.scaled_dot_product_attention` kernel carries `~1.6 ms/step` higher dispatch/workspace overhead (`944 MB` vs `753 MB` peak VRAM) on ultra-short `T=3` sequences than explicit `3×3` `q @ k.T` softmax used in `eager_reference`.
   - **Explicit `torch.compile` Disclosure:** `H3b_adamw_compile` is recorded as `unavailable` (Windows without MSVC/Triton — zero silent fallback).

---

## Full Interleaved Timing Table (5 Rounds × 200 Steps)

| Arm ID | Mode | Median ms/step | Mean ± SD (ms) | Median Warmup (s) | Median E2E 200-step (s) | Peak VRAM (MB) | Ratio vs Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `H3a_go_muon_svd` | `gpu_resident_chunk_sync` | **87.128** | 88.682 ± 3.857 | 0.919 (R1: 19.584) | 18.295 | 1,083.9 | 1.000× (ref) |
| `H3a_go_muon_pe5` | `gpu_resident_chunk_sync` | **48.115** | 48.223 ± 0.805 | 0.516 | 10.178 | 1,083.9 | **1.811×** |
| `H3a_go_muon_pe3` | `gpu_resident_chunk_sync` | **45.867** | 45.722 ± 1.015 | 0.484 | 9.676 | 1,083.9 | **1.900×** |
| `H3a_go_muon_pe2` | `gpu_resident_chunk_sync` | **43.663** | 43.547 ± 0.290 | 0.469 | 9.165 | 1,083.9 | **1.995×** |
| `H3a_go_muon_pe1` | `gpu_resident_chunk_sync` | **41.760** | 41.721 ± 0.464 | 0.447 | 8.791 | 955.8 | **2.086×** |
| `H3b_adamw_eager_ref` | `eager_reference` | **9.739** | 10.236 ± 1.109 | 0.097 | 2.137 | 752.6 | 1.000× (ref) |
| `H3b_adamw_resident_step_sync` | `gpu_resident_step_sync` | **13.684** | 13.831 ± 0.354 | 0.119 | 2.857 | 943.8 | 0.712× |
| `H3b_adamw_resident_chunk_sync` | `gpu_resident_chunk_sync` | **11.362** | 11.356 ± 0.093 | 0.113 | 2.387 | 943.8 | 0.857× |
| `H3b_adamw_cudagraph` | `cudagraph` | **9.926** | 9.961 ± 0.131 | 0.091 | 2.076 | 1,007.8 | 0.981× |
| `H3b_adamw_compile` | `compile` | — | — | — | — | — | `unavailable` (Windows no MSVC/Triton) |
| `H3b_muon_eager_ref` | `eager_reference` | **22.632** | 22.317 ± 1.307 | 0.237 | 4.835 | 815.8 | 1.000× (ref) |
| `H3b_muon_resident_step_sync` | `gpu_resident_step_sync` | **23.010** | 23.137 ± 0.836 | 0.204 | 4.807 | 1,007.1 | 0.984× |
| `H3b_muon_resident_chunk_sync` | `gpu_resident_chunk_sync` | **21.936** | 22.153 ± 0.965 | 0.196 | 4.594 | 1,007.1 | 1.032× |
| `H3b_muon_cudagraph` | `cudagraph` | **10.576** | 10.587 ± 0.080 | 0.123 | 2.231 | 1,071.1 | **2.140×** |
| `H3b_angmuown_eager_ref` | `eager_reference` | **27.156** | 27.508 ± 2.182 | 0.287 | 5.726 | 880.6 | 1.000× (ref) |
| `H3b_angmuown_resident_step_sync` | `gpu_resident_step_sync` | **28.201** | 28.224 ± 0.952 | 0.237 | 5.882 | 1,071.8 | 0.963× |
| `H3b_angmuown_resident_chunk_sync` | `gpu_resident_chunk_sync` | **26.629** | 27.311 ± 1.384 | 0.241 | 5.567 | 1,071.8 | 1.020× |

---

## Implications for Campaign v2 Paper & $H_3$ Evaluation
- We can now cleanly separate **algorithmic speedup** (`PE5` vs `SVD` = **`1.811×`** under identical harness) from **systems capture speedup** (`Muon` CUDAGraph = **`2.140×`**), without ever overclaiming a fake `gpu_resident` speedup on tiny `T=3` sequences!
- Next step for $H_{3a}$: `v2_s5_02_pe_sweep` (25 runs on `{101..105}`) will measure whether `PE1/PE2/PE3` preserve `Go-MUON`'s `T_s99` accuracy and stability relative to `PE5` and `SVD`.
