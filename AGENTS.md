# Project research instructions

## Evidence and scope

For the January verification, see the [selection protocol](reports/january-protocol.md),
[independent review](reports/reviews/2027-01-01-independent.md) and
[new evidence](reports/generated/january.md). The [CPU instructions](docs/reproduction.md#reproduce-the-january-2027-audit)
distinguish public and local coverage. Preserve the selection and dated results.
Use the [retraining handoff](reports/reviews/2027-01-01-independent.md#handoff-for-retraining)
before launching a new campaign.

Start in this repository. Read [the research plan](reports/plan.md), [registration](reports/preregistration.md) and [run matrix](reports/runs.md). Keep the registration, historical logs, stage result files and checkpoints intact. A correction belongs in a dated report or a new experimental version. For the independent reconstruction see the [scope](reports/record-check-plan.md), [claims and evidence](reports/reviews/record-verification.md), [method comparison](reports/reviews/method-fidelity.md) and [monitoring changes](reports/reviews/monitoring-fidelity.md). The [earlier protocol](reports/audit-protocol.md) and [earlier code review](reports/reviews/technical-audit.md) are historical documents.

Use [the CPU installation](docs/reproduction.md) for audit work. Disable accelerators for tests, scoring and rendering. Rebuilding the publication requires no checkpoint inference. Write any new selective checks to a separate dated location. Treat the [future training campaign](reports/reviews/record-verification.md#handoff-for-retraining) as separate work. Do not mix corrected models, measurement policies, or diagnostic checks with the original screening groups.

## Experiments and publication

Before new scientific runs, specify hypotheses, comparators, matched seeds, thresholds, failure handling and the stopping rule. Publish the design, source, tests and planned comparisons before training. Use fresh run IDs, version checkpoints and retain failed attempts. Update the [experiment index](reports/experiments/experiments.md), lessons, progress, evidence, paper and model collection after runs. Keep credentials and caches out of commits.

Run the full tests and [regenerate publications](scripts/regenerate_all.py) from the root as described in the [reproduction guide](docs/reproduction.md). Edit the generators for numbers, plots and manuscript content. Preserve existing visualizations and their explanatory context. Inspect the PDF and both the static explorer and local dashboard after rendering. Link conclusions to the source records and upstream methods. Keep discovery and confirmation distinct. Record independent scientific reviews under [reports/reviews](reports/reviews/).
