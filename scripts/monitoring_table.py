"""Reconstruct screening coverage from raw histories without reading audit summaries."""

import json
import math
from collections import Counter
from pathlib import Path


def monitoring_counts(run: dict) -> Counter:
    """Distinguish logged events, usable measurements and verified early stops."""
    cfg, history = run["config"]["train"], run["eval_history"]
    budget, horizon = cfg["search_budget"], cfg["stability_horizon"]
    final = run["steps_executed"]
    steps = [row["step"] for row in history]
    if not steps or steps != sorted(set(steps)) or steps[-1] != final:
        raise ValueError(f"Unordered, repeated or missing final observation in {run['run_id']}")
    expected = {0, final}
    for step in range(1, final):
        every = cfg["eval_every_early"] if step <= cfg["eval_early_until"] else cfg["eval_every_late"]
        if step % every == 0:
            expected.add(step)

    # Treat a failed run as observable only up to the first nonfinite evaluation.
    counts = Counter(runs=1, rows=len(steps), missing=len(expected.difference(steps)),
                     early=int(final < budget + horizon),
                     raw_flags=sum(row["trigger"] == "train_drop" for row in history))
    start = None
    first = None
    first_drop = None
    qualifying = None
    valid_steps = set()
    for row in history:
        if any(isinstance(v, float) and not math.isfinite(v) for v in row.values()):
            break
        valid_steps.add(row["step"])
        if row["trigger"] == "train_drop":
            counts["valid_flags"] += 1
            counts["recovered"] += int(row["train_acc"] >= cfg["train_drop_trigger_acc"])
        # Track the current suffix independently of the trainer and saved summary.
        if first is not None and row["test_acc"] < 0.95 and first_drop is None:
            first_drop = row["step"]
        if row["test_acc"] < 0.99:
            start = None
        elif start is None:
            start = row["step"]
            if first is None and start <= budget:
                first = start
        if qualifying is None and start is not None and start <= budget and row["step"] == start + horizon:
            qualifying = start
            counts["verified"] = int(counts["early"] and row["step"] == final)
    counts["missing_finite"] = len(expected - valid_steps)
    if len(valid_steps) == len(history):
        counts["finite_runs"] = 1
        counts["probes"] = int(run["collapse_probe"] is not None)
        if (run["collapse_probe"] or {}).get("collapse_step") != first_drop:
            raise ValueError(f"Probe time disagrees with observed drop for {run['run_id']}")
        aligned = run["mech_history"] and run["mech_history"][-1]["step"] == final
        counts["unaligned"] = int(not aligned)
        if aligned:
            pre = run["mech_history"][-1]["nlm_grad_weight_cos"]
            counts["cosine_mismatch"] = int(pre != run["final_geometry"]["nlm_grad_weight_cos"])
        for diag in [*run["mech_history"], run["final_fourier"]]:
            for name in ("family_power_share", "centered_family_power_share", "common_mode_power_share"):
                counts["out_of_range"] += int(name in diag and not 0 <= diag[name] <= 1)
        task = run["config"]["task"]
        if task["batch_size"] is not None and not task["drop_last"]:
            # Grid cardinality follows the ordered pairs in src/fastgrok/data.py.
            p, b = task["modulus"], task["batch_size"]
            n = int(p * (p - int(task["name"] == "mod_div_power")) * task["train_fraction"])
            batches = math.ceil(n / b)
            for row in history:
                t = row["step"]
                seen = t * b - (t // batches) * (batches * b - n)
                counts["different_epoch"] += int(abs(row["epoch"] - seen / n) > 1e-10)
            if qualifying is not None and qualifying >= batches and n % b:
                counts["short_charge"] = int(run["flops_to_sustained_99"] == qualifying * run["flops_per_step"])
    return counts


def write_monitoring_table(root: Path) -> None:
    """Publish a compact table linked to each stage, preserving the original records."""
    groups = {}
    total = Counter()
    for path in sorted((root / "results").glob("stage*/*.json")):
        run = json.loads(path.read_bytes())
        task = run["config"]["task"]
        batch = "full" if task["batch_size"] is None else "minibatch"
        row = monitoring_counts(run)
        groups.setdefault((path.parent.name, batch), Counter()).update(row)
        total.update(row)
    if not total:
        raise ValueError("No stage records for monitoring reconstruction")
    lines = [
        "# Screening observations and stopping rules", "",
        "Each row groups [original results](../../results/) by stage and batch policy. "
        "The [calculator](../../scripts/monitoring_table.py) reads each evaluation history "
        "and its own schedule. See the [independent review](../reviews/monitoring-fidelity.md).", "",
        "| Stage and batch | Runs | Logged rows | Scheduled rows absent | Scheduled rows absent or invalid | "
        "Early stops | Stops verified | All drop flags | Valid flags | Valid flags at or above threshold |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    fields = ("runs", "rows", "missing", "missing_finite", "early", "verified",
              "raw_flags", "valid_flags", "recovered")
    labels = [(f"[{stage}](../../results/{stage}/) {batch}", row)
              for (stage, batch), row in groups.items()]
    for label, row in [*labels, ("**Total**", total)]:
        lines.append(f"| {label} | " + " | ".join(f"{row[k]:,}" for k in fields) + " |")
    lines.extend([
        "",
        "The schedule includes initialization, periodic evaluations and the last update. "
        "Drop flags may coincide with scheduled rows. Only the finite prefix of each history supplies valid measurements. "
        "The last column counts flags whose recorded training accuracy already met the trigger threshold. "
        "It cannot reveal an unmeasured earlier state.", "",
        "An early stop is verified when the uninterrupted sequence of recorded test accuracies at or above "
        "the [registered threshold](../preregistration.md) "
        "starts within the search budget and ends exactly one configured horizon later at the final update. "
        "This checks observed windows only. It cannot certify uninterrupted accuracy between evaluations.", "",
        "## Other checks on complete finite histories", "",
        f"Among {total['finite_runs']:,} finite runs the {total['probes']:,} recorded probes each match "
        "the first observed test drop below 95% after a 99% crossing within the search budget. "
        f"The final update lacks a diagnostic in {total['unaligned']:,} runs. "
        f"The final gradient cosine differs from the aligned diagnostic in {total['cosine_mismatch']:,} "
        "of the finite runs. "
        f"The number of raw, centered or common-mode power shares outside [0, 1] is {total['out_of_range']:,}.", "",
        f"In {total['different_epoch']:,} minibatch evaluations, the archived update fraction differs from "
        "the number of examples seen divided by the training set size by more than 1e-10. "
        f"In {total['short_charge']:,} runs, the estimated work to the qualifying start charges every update "
        "at the nominal batch size despite at least one shorter batch. The difference affects estimates of "
        "work per example. It does not change observed update counts or measured counters.", "",
    ])
    target = root / "reports" / "generated" / "monitoring.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
