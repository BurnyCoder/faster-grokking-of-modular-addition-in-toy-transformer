# Campaign v2 Run Matrix & Resource Ledger

**Status:** Stage 4R complete (`140 / 140`, merged via PR #21) · `S5-02` timing benchmark complete (`1.811×` PE5/SVD, `2.140×` Muon CUDAGraph) · `v2_s5_00_readout` (`42` runs) running now · Confirmation seeds `{0..19}` 100% untouched (`0` runs).  
**Protocol:** [preregistration-v2.md](preregistration-v2.md) · **Historical v1 Matrix (frozen):** [runs.md](runs.md)  
**Output Namespace:** `results/v2/<stage>/`, `checkpoints/v2/<stage>/`, `logs/v2/`  
**Hardware:** Local NVIDIA GeForce RTX 5070 Laptop GPU (8,151 MiB VRAM, TF32 disabled, sequential 1-process execution), PyTorch `2.11.0+cu128`.  
**Compute Cost:** \$0.00 (local workstation GPU; no cloud pods).  
**Observed Resource Envelope (from v1 hardware snapshots):** Peak GPU VRAM `< 400 MiB` (~5% of 8 GiB), Process RAM `~1.5–2.2 GiB`, CPU utilization `~25–35%`.

---

## How Campaign v2 Differs from Frozen v1 Screening Runs

| Dimension | Frozen v1 Screening (`results/stage1..4/`) | Campaign v2 (`results/v2/`) |
|---|---|---|
| **Seeds** | `{101, 102, 103}` only (selection & reporting shared) | Disjoint `{101..103}` (S4R) → `{101..105}` (S5) → **untouched `{0..19}` (S6)** |
| **Monitoring** | Early-stopping at verification; pre-update full-batch latch; no minibatch drop trigger | Full `search_budget + H_min` budget; every-update post-update full-train check on all modes |
| **Clocks** | Single `train_wall_s` (onset only in headline) | Four separate clocks (`train`, `eval`, `mech`, `end_to_end`) + both onset & verification |
| **Provenance** | Config JSON only | Adds `git_commit`, `git_dirty`, `init_weight_sha256`, `split_indices_sha256`, `software_env` |
| **Crash Recovery** | Terminal checkpoint only | Periodic atomic `.resume.*` snapshots every 1,000 steps / 10 min + `--auto-resume` |
| **2L Architecture** | `local_preln` (`x + A(LN(x))`, `nn.Linear` init) | Primary `grokfast` (`LN(x) + A(LN(x))`, MHA init) + 5-seed `local_preln` & `openai_postln` bridges |
| **Reversal Hygiene** | Ordered split only | Tracks `test_acc_no_rev` on ordered splits + dedicated `split_mode="unordered"` sensitivity block |

---

## Planned Campaign v2 Run Matrix

| Stage ID | Status | Task & Architecture | Seeds | Runs | Budget (`Search + H_min`) | Est. GPU Time | Purpose & Hypotheses |
|---|---|---|---|---:|---|---:|---|
| `v2_s4r_diag` | **Done (5/5)** | Nanda 1L `p=113` 30% FB (`Go-MUON SVD stock_ce`) | `101` (3× default + 2× deterministic) | 5 | `5,000 + 5,000` | 1.30 h actual | **Solved:** Default CUDA nondeterminism flipped 1/3 runs (`DNF/50 col` vs `T_s99=910/0 col`); deterministic CUDA was 100% bitwise identical (`DNF/73 col`) |
| `v2_s4r_nanda` | **Done (39/39)** | Nanda 1L `p=113` 30% FB (13 symmetric configs) | `101–103` | 39 | `10,000 + 5,000` | 7.60 h actual | **Complete:** AngularMuown `640` (0/3 col, ±clip identical), C-Muon `650` (0/3), SOAP-3e-3 `1,100` (0/3), Muon `1,110` (0/3, fastest `W_ver=161.6s`), Go-MUON+Clip `1,420` (0/3 vs 1/3 no-clip); SOAP-6e-3 collapsed 3/3 |
| `v2_s4r_power` | **Done (60/60)** | Power 2L `grokfast` `p=97` (50% BS=512, 30% BS=512, 50% FB) | `101–103` | 60 | `6k/10k + 5k` | ~13.0 h actual | **Complete:** Exposed `grokfast` readout slingshots (`98–100%` linear probe during collapse!) even in full-batch; `Muon(0.06)` sole 0/3-collapse 3/3 qualifier on `P2L50` (`960`, `W_ver=252.3s`); `AngularMuown` fastest `T_s99` (`270/760/320`) but 3/3 late drops; `Go-MUON`/`SOAP`/`AdamW` DNF 3/3 |
| `v2_s4r_noncomm` | **Done (36/36)** | Power 2L `grokfast`: `S5` (50% BS=960) & `mod_div` (50% BS=512) | `101–103` | 36 | `15k/10k + 5k` | 11.75 h actual | **Complete:** On $S_5$, `AngularMuown` `700` (3/3, `W_ver=322.9s`, 1/3 col) beat `Muon` `2,300` (3/3, `353.3s`, 2/3 col); on `mod_div`, `Muon` `970` (3/3, 0/3 col) beat `AngularMuown` (`460`, 2/3, 3/3 col); `Go-MUON` & 3 `AdamW` grids DNF (`95–100%` probe acc!) |
| `v2_s5_00_readout` | **Running (0/42)** | `grokfast` 2L readout-slingshot cure (`aux_lr=3e-4`, `Go-MUON lr=0.02`), Goldilocks `AdamW` (`3e-4/1.0`, `1e-3/0.3`), `Muon(0.06)` on `P2L30` | `101–103` | 42 | `6k/10k/15k + 5k` | ~6.8 h | Close Review #3 Gaps 1–3 across all 4 `grokfast` 2L regimes before Stage 6 lock |
| `v2_s5_01_ablations` | Planned | Nanda 1L (15 matched arms) + Power 2L 50% (6 arms) + Track 2B (4 arms) | `101–105` (`101–103` T2B) | 117 | `10k/6k + 10k` | ~12.0 h | $H_6$ single-factor ablations: clipping, angular schedule, shrinkage match, C-Muon norm, Che `B_bar`, Haar QR, clean 2-table scale |
| `v2_s5_02_timing` | **Timing Done; PE Sweep Planned** | Nanda 1L `p=113` 30% FB (`S5-02` 5-round timing DONE in 9.4m; PE1/2/3/5 sweep queued) | `101–105` | 25 + timing | `10,000 + 10,000` | 0.16 h + ~3.0 h | **Timing Done:** `PE5/SVD=1.811×`, `Muon CUDAGraph=2.140×`, `compile=unavailable`; PE accuracy sweep queued |
| **LOCK GATE** | Planned | Commit `reports/v2-lock-manifest.json` + tag `v2-pre-confirmation-lock` | — | — | — | — | Freeze Cand A, Cand B, and fastest baseline per benchmark BEFORE opening `{0..19}` |
| `v2_s6_01_nanda` | Planned | Nanda 1L `p=113` 30% FB: $H_1$ (4 arms × 20), $H_2$ $2\times 2$ (6 extra arms × 20 + 5×50k stress), $H_4$ milestones + random-label, Unordered split (4×10) | `0–19` (`0–9` unord, `0–4` stress/H4) | ~245 | `15,000 + 10,000` (`50k` stress) | ~28.0 h | Confirmatory $H_1$ (2/6 Holm), $H_2$ McNemar + stress, $H_4$ causal Fourier, unordered-pair sensitivity |
| `v2_s6_02_power_h5` | Planned | Power 2L `grokfast`: 50% BS=512 (4×20), 30% BS=512 (4×20), 50% FB (3×10), `local_preln` & `openai_postln` bridges (3×5×2), $H_5$ `S5` (5×10) & `mod_div` (4×10), Sensitivity (`50–54`) | `0–19`, `0–9`, `0–4`, `50–54` | ~340 | `8k/15k/25k + 10k` | ~30.0 h | Confirmatory $H_1$ (4/6 Holm), cross-arch bridges, $H_5$ vs tuned AdamW + spherical rate, sensitivity |
| `v2_s7_optional` | Optional | Alternative methods (`Scion` / `PSGD`) if warranted after Stage 6 | `101–103` → `200–219` | TBD | `10k + 10k` | Optional | Strictly separate exploratory follow-up |

**Estimated Total Local Compute:** ~88 GPU hours (~3.7 days wall clock, well inside the 1-week budget, \$0 cloud cost). Actual per-step timings will be updated from measured Stage 4R and Stage 5 runs after each milestone.
