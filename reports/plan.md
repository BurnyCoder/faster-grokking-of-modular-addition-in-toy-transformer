# Research and publication plan

## Question

Can one training recipe reach and maintain high held-out accuracy in fewer updates and less time than competitive alternatives, without an increase in later failures? Track these endpoints separately. Compare the same model, initialization, split and training budget within each benchmark. Use a held-out block of paired seeds for inference. The current [archive](generated/archive.md) covers screening. It leaves the [registered hypotheses](preregistration.md) open.

## Work completed and evidence available

1. **Study design.** Keep the [literature review](literature-review.md), [prior results](state-of-the-art-review.md), [standardized methods](standardized-methods-review.md) and [protocol](preregistration.md) together. The protocol includes amendments made during screening. Its intended comparisons should be checked against the actual settings.
2. **Implementation.** The [package](../src/fastgrok/), [stage definitions](../scripts/run_stage.py), [tests](../tests/) and [dashboard](../ui/live_dashboard.html) support training and inspection. The [method review](reviews/method-fidelity.md) distinguishes the recorded models and optimizers from upstream methods and documents prospective fixes.
3. **Screening.** [The pilot, single-seed controls, candidate selection and task extensions](experiments/experiments.md) cover the first part of the [run matrix](runs.md). Stage 4 is incomplete. No archived confirmation study or complete systems comparison is available.
4. **Independent CPU audit.** Preserve original records. Reconstruct endpoints from evaluation histories, retain failures and identify missing settings. Use the [machine-readable audit](../docs/data/audit.json), [configuration inventory](generated/configurations.md) and [checkpoint mapping](generated/hub.json) as evidence. The [independent review](reviews/record-verification.md) compares first crossings with verification and documents the [targeted CPU evaluations](../results/2026-12-31/harmonic.json). Only those endpoints were rerun in this review.

## Publication and verification

The [January protocol](january-protocol.md) specifies independent record checks
and selected CPU inference. The [review](reviews/2027-01-01-independent.md) and
[results](generated/january.md) identify conclusions that depend on the sampled
seeds, observation frequency or reference implementation. The procedure does
not add confirmation seeds.

Regenerate tables, figures, architecture and training diagrams, the short illustrated summary, poster, animated comparison, manuscript and static explorer from common data. Verify links, axes, denominators, captions and examples against individual run records. Keep the [live dashboard](../src/fastgrok/dashboard_server.py) distinct from the static explorer. Publish the report and links to the paper, data, website and checkpoint cards with an explicit screening-only interpretation. Track delivered artifacts and unfinished work in [progress](progress.md) and the [README](../README.md).

## Future experiments

Campaign v2 operationalizes the handoff below under a frozen, separately versioned protocol: see [preregistration-v2.md](preregistration-v2.md), [runs-v2.md](runs-v2.md), and [v2_review_01_protocol.md](reviews/v2_review_01_protocol.md). All v1 records remain frozen and strictly separated from `results/v2/`.

1. Before long training, implement periodic atomic checkpoints, verify restart equivalence and publish the exact comparison matrix and analysis choices. Preserve historical checkpoints as recorded. For upstream replications, match the reference architecture, initialization, parameter groups, clipping set and schedule across arms. Freeze any remaining local differences in writing.
2. Fill the missing screening comparisons using a single version of the monitoring policy for all paired arms. Keep local and upstream variants separate. Allocate comparable search resources to baselines. Explicitly decide whether candidate B requires clipping. The selected unclipped recipe differs from the original definition.
3. Run the planned component ablations and separate systems benchmark. Record end-to-end timing as well as training counters, warm-up, repeated measurements and resource use. This requires a later hardware campaign. No GPU work belongs to this audit.
4. Freeze the selected configurations and eligible baselines before examining confirmation seeds. Use the [prospective matrix](runs.md#future-experiments) for the paired tests, stress tests, sensitivity sweeps and optional alternatives. Retain negative results and failed attempts. Update the run ledger, reports, visualizations and published checkpoint records after each completed comparison.

No elapsed-time percentage can be inferred for the whole plan from the completed screening count. The remaining matrix depends on the scope of replication, available hardware and the observed cost of corrected monitoring.
