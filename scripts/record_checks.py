"""Reconstruct the archived decisions with counts, without importing the trainer.

Use the ordered indices from torch.randperm as specified in the historical data
builder. No model is loaded. Source: https://docs.pytorch.org/docs/stable/generated/torch.randperm.html
"""
from bisect import bisect_left, bisect_right
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def crossing(steps, counts, n, percent, budget, horizon):
    """Scan all eligible starts using exact counts and the closed interval in §4."""
    first = None
    for i, t in enumerate(steps):
        if t > budget:
            break
        if 100 * counts[i] < n * percent:
            continue
        if first is None:
            first = t
        end = t + horizon
        if end > steps[-1]:
            break
        # A check strictly after the right edge establishes follow-up, but its
        # accuracy is outside the window. Never interpolate a missing observation.
        if 100 * min(counts[i:bisect_right(steps, end)]) >= n * percent:
            return first, t, steps[bisect_left(steps, end)]
    return first, None, None


@lru_cache(maxsize=32)
def partition(name, p, fraction, seed):
    """Replay the split on CPU. Index pairs by quotient and remainder."""
    import torch
    width = p - int(name == "mod_div_power")
    total = p * width
    cut = int(fraction * total)
    order = torch.randperm(total, generator=torch.Generator().manual_seed(seed), device="cpu")
    train, test = set(order[:cut].tolist()), order[cut:].tolist()
    if len(train) != cut or train.intersection(test) or len(set(test)) != len(test):
        raise ValueError("Invalid partition")
    reverse = sum((idx % p) * p + idx // p in train for idx in test) if name.startswith("mod_add") else None
    labels = None
    if name == "random_label_nanda":
        rng = torch.Generator().manual_seed(seed + 999983)
        labels = torch.randint(p, (total,), generator=rng, device="cpu").tolist()
    return cut, test, reverse, labels, sha256(order[cut:].numpy().tobytes()).hexdigest()


PERMS = list(permutations(range(5)))


def target(name, p, index, labels):
    """Check task semantics independently of target tensors or formatted prompts."""
    a, b = divmod(index, p - int(name == "mod_div_power"))
    if name == "mod_div_power":
        b += 1
        # Verify the defining equation b*y = a mod p by enumerating the small table.
        y, = (c for c in range(p) if b * c % p == a)
    elif name == "s5_power":
        y = PERMS.index(tuple(PERMS[b][i] for i in PERMS[a]))
    elif name == "random_label_nanda":
        y = labels[index]
    elif name.startswith("mod_add"):
        y = (a + b) % p
    else:
        raise ValueError(name)
    return (a, b), y


def check_example(sample, operands, label, failed):
    """Check both operands, target, recorded decision and rank order of printed scores."""
    digits = list(map(int, re.findall(r"\d+", sample["prompt"])))
    if (tuple(digits[:2]) != operands or digits[-1] != label or sample["ground_truth"] != label
            or sample["correct"] != (sample["prediction"] == label)):
        raise ValueError(f"Incorrect example for {operands}")
    scores = [v["prob"] for v in sample["top3"]]
    if failed:
        return False
    if (sample["top3"][0]["class"] != sample["prediction"]
            or any(not 0 <= prob <= 1 for prob in scores)
            or scores != sorted(scores, reverse=True) or sum(scores) > 1 + 1e-10):
        raise ValueError(f"Invalid top scores for {operands}")
    return True


def check_run(r, splits):
    """Cross-check a single raw result before any output sanitization."""
    cfg, history = r["config"], r["eval_history"]
    task, train, metric = cfg["task"], cfg["train"], r["stability"]
    name, p = task["name"], task["modulus"]
    key = name, p, task["train_fraction"], task["split_seed"]
    cut, test, reverse, labels, digest = partition(*key)
    split = "-".join(map(str, key))
    splits[split] = dict(train=cut, test=len(test), reverse=reverse, sha256=digest)
    steps = [v["step"] for v in history]
    if steps != sorted(set(steps)) or steps[0] != 0 or steps[-1] != r["steps_executed"]:
        raise ValueError(f"Invalid step sequence for {r['run_id']}")
    valid = [v for v in history if math.isfinite(v["test_loss_fp64"]) and math.isfinite(v["train_loss_fp64"])]
    if valid != history[:len(valid)]:
        raise ValueError("A nonfinite interval requires manual review")
    counts = {}
    for field, n in (("train_acc", cut), ("test_acc", len(test))):
        exact = [v[field] * n for v in valid]
        if any(not 0 <= x <= n or abs(x-round(x)) > 1e-8 for x in exact):
            raise ValueError(f"Impossible {field} in {r['run_id']}")
        counts[field] = list(map(round, exact))
    trained = next((t for t, c in zip(steps, counts["train_acc"]) if 100*c >= 99*cut), None)
    if trained != metric["t_train_99"]:
        raise ValueError(f"Train crossing mismatch in {r['run_id']}")
    for q in (95, 99):
        first, start, verified = crossing(steps[:len(valid)], counts["test_acc"], len(test), q,
                                          train["search_budget"], train["stability_horizon"])
        if (first, start) != (metric[f"t_first_{q}"], metric[f"t_sustained_{q}"]):
            raise ValueError(f"Threshold mismatch in {r['run_id']}")
    seconds = {v["step"]: v["train_wall_s"] for v in history}
    if seconds[steps[-1]] != r["total_train_wall_s"] or seconds.get(start) != metric["w_sustained_99"]:
        raise ValueError(f"Clock mismatch in {r['run_id']}")
    failed = len(valid) != len(history)
    samples = r["sample_predictions"]
    usable = sum(check_example(s, *target(name, p, test[i], labels), failed) for i, s in enumerate(samples))
    any_first = next((v["step"] for v in valid if 100*round(v["test_acc"]*len(test)) >= 99*len(test)), None)
    return dict(split=split, observations=len(valid), invalid=len(history)-len(valid),
                samples=len(samples), usable=usable, first_any=any_first, first=first,
                sustained=start, verified=verified, verified_seconds=seconds.get(verified),
                terminal_pass=not failed and 100*counts["test_acc"][-1] >= 99*len(test))


def write_checks(tables, contrasts, names):
    """Report all runs, including intervals that could only be recognized later."""
    splits, rows = {}, {}
    for path in sorted(ROOT.glob("results/stage*/*.json")):
        rows[path.stem] = check_run(json.loads(path.read_bytes()), splits)
    saved = json.loads((ROOT / "results/audit/endpoints.json").read_bytes())
    if set(splits) != set(saved["splits"]):
        raise ValueError("Split coverage changed")
    for key, s in splits.items():
        old = saved["splits"][key]
        if s["sha256"] != old["split_sha256"] or (s["reverse"] is not None and s["reverse"] != old["reverse_in_train"]):
            raise ValueError(f"Split mismatch for {key}")
    for model in saved["checkpoints"]:
        rid = model["id"]
        r = json.loads((ROOT / tables.rows[rid]["source"]).read_bytes())
        if model["step"] != r["steps_executed"] or model["split"] != rows[rid]["split"]:
            raise ValueError(f"Endpoint identity mismatch for {rid}")
        for side in ("train", "test"):
            n = splits[model["split"]][side]
            if model[side]["n"] != n or model[side]["correct"] != round(n*r["eval_history"][-1][side+"_acc"]):
                raise ValueError(f"Saved count mismatch for {rid} on {side}")
    out = ROOT / "reports/generated"
    (out/"record-checks.json").write_text(json.dumps(dict(splits=splits, runs=rows), indent=2,
                                                     allow_nan=False)+"\n", encoding="utf8")
    late = [i for i, v in rows.items() if v["first"] is None and v["first_any"] is not None]
    missed = [v for v in rows.values() if v["sustained"] is None]
    def total(field):
        return sum(r[field] for r in rows.values())
    text = ["# Crossing, verification and final accuracy", "",
            "Reconstruction from [all runs](configurations.md) using [integer counts](../../scripts/record_checks.py). "
            "The [machine-readable checks](record-checks.json) include every run and split. "
            "These are retrospective comparisons of selected settings. The training counters exclude separate evaluations and diagnostics.", "",
            f"Of {len(missed)} runs without a qualifying window, **{sum(v['terminal_pass'] for v in missed)} ended at or above 99%**. "
            f"In {len(late)} cases the first recorded 99% came after the search deadline. "
            "An absent in-budget crossing does not imply the threshold was never reached.", ""]
    text.extend(f"- [{i}](../../{tables.rows[i]['source']}) first reached 99% at update {rows[i]['first_any']:,} after a {tables.rows[i]['search']:,}-update search." for i in late)
    text += ["", "## When could the result be known?", "",
             "The registered metric uses the start of the qualifying interval. Verification requires observing its full duration. "
             "The second counter uses the first evaluation at or after the interval ends. Times are medians of the same seeds. "
             "A dash withholds both medians when any seed lacks a qualifying window. Follow the seed links for raw counters.", "",
             "| Task | Setting | Seeds | Median seconds to start | Median seconds through verification |",
             "|---|---|---|---:|---:|"]
    for task, *keys in contrasts:
        for name, key in zip(names, keys, strict=True):
            group = tables.get(key)
            starts = [r["wall"] for r in group]
            ends = [rows[r["id"]]["verified_seconds"] for r in group]
            links = " / ".join(f"[{r['seed']}](../../{r['source']})" for r in group)
            clocks = "— | —" if None in ends else f"{median(starts):.2f} | {median(ends):.2f}"
            text.append(f"| {task} | {name} | {links} | {clocks} |")
    text += ["", "## Coverage", "",
             f"Both accuracy fractions were consistent with integer counts at {total('observations'):,} finite evaluations. "
             f"Excluded {total('invalid'):,} observations with nonfinite losses from the count checks. "
             f"All {total('samples'):,} stored example operands, targets and correctness flags matched the reconstructed "
             f"held-out order and task rules across {len(splits)} splits. Of these, {total('usable'):,} had usable ranked scores. "
             "This checks internal consistency. It cannot verify unsaved predictions. "
             f"The archived CPU counts for {len(saved['checkpoints'])} endpoints agree with final fractions. "
             "See [stored CPU measurements](../../results/audit/endpoints.json) and [monitoring](monitoring.md)."]
    (out/"verification.md").write_text("\n".join(text)+"\n", encoding="utf8")
