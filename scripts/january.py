"""Reconstruct the original screening evidence without using a previous audit index."""
from bisect import bisect_left
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/2027-01-01"
LOG_ROW = re.compile(r"\| step=(\d+) .*?train_acc=([\d.]+) test_acc=([\d.]+)")


def window(history, threshold, budget, horizon):
    """Scan backward for the next failed observation. Both endpoints are included."""
    steps = [t for t, _ in history]
    if not steps or any(a >= b for a, b in zip(steps, steps[1:])):
        raise ValueError("Missing or unordered evaluations")
    first = start = verified = None
    fail = math.inf
    for t, acc in reversed(history):
        if not (0 <= acc <= 1):
            raise ValueError("Invalid accuracy")
        if acc < threshold:
            fail = t
        elif t <= budget:
            first = t
            if t + horizon < fail and t + horizon <= steps[-1]:
                start = t
                verified = steps[bisect_left(steps, t + horizon)]
    return first, start, verified


def reconstruct(path):
    """Check record identity, rounded log output, decision rules and observation gaps."""
    raw = json.loads(path.read_bytes())
    cfg, history = raw["config"], raw["eval_history"]
    train, task = cfg["train"], cfg["task"]
    cap, span = train["search_budget"], train["stability_horizon"]
    log = ROOT / "logs" / raw["log_path"].replace("\\", "/").split("/")[-1]
    text = log.read_text(encoding="utf8")
    logged_cfg, _ = json.JSONDecoder().raw_decode(text.split("Config: ", 1)[1].lstrip())
    if cfg != logged_cfg or raw["run_id"] != path.stem or cfg["run_id"] != path.stem:
        raise ValueError(f"Identity mismatch in {path}")
    pairs = [(r["step"], r["test_acc"]) for r in history]
    end = pairs[-1][0]
    if end != raw["steps_executed"] or task["split_seed"] != train["seed"]:
        raise ValueError(f"Unexpected final step or split seed in {path}")
    # Console logs deliberately thin the evaluations. Check each printed row against
    # the complete JSON history, without treating omitted lines as missing evaluations.
    printed = {str(r["step"]): (f"{r['train_acc']:.4f}", f"{r['test_acc']:.4f}") for r in history}
    logged = LOG_ROW.findall(text)
    clocks = {r["step"]: r["train_wall_s"] for r in history}
    if list(clocks.values()) != sorted(clocks.values()):
        raise ValueError(f"Training counter decreased in {path}")
    # Apply the registered cadence to the original observations, including drop checks.
    scheduled = set(range(0, min(2000, end) + 1, 10)) | set(range(2050, end + 1, 50))
    # Keep the terminal observation even off cadence so censoring is unchanged.
    regular = [(t, a) for t, a in pairs if t in scheduled or t == end]
    row = dict(id=path.stem, seed=train["seed"], task=task["name"], fraction=task["train_fraction"],
               log=log.name, source=path.relative_to(ROOT).as_posix(),
               evaluations=len(history), end=end, budget=cap, horizon=span,
               logged=len(logged), log_agrees=bool(logged) and all(printed.get(t) == (a,b) for t,a,b in logged),
               missing_scheduled=len(scheduled.difference(clocks)),
               invalid=any(not math.isfinite(v[k]) for v in history for k in ("test_loss_fp64","train_loss_fp64")),
               reached_train=next((v["step"] for v in history if v["train_acc"] >= .99), None),
               final=pairs[-1][1], truncated=end < cap + span)
    mismatches = []
    for pct in (95, 99):
        first, start, verify = window(pairs, pct / 100, cap, span)
        row[f"first{pct}"], row[f"start{pct}"], row[f"verified{pct}"] = first, start, verify
        for field, value in (("t_first", first), ("t_sustained", start), ("w_sustained", clocks.get(start))):
            name = f"{field}_{pct}"
            if raw["stability"][name] != value:
                mismatches.append(name)
    first, start, verify = row["first99"], row["start99"], row["verified99"]
    low = first is not None and any(t > first and a < .95 for t, a in pairs)
    for field, value in (("collapsed", low), ("t_train_99", row["reached_train"]), ("final_test_acc", row["final"])):
        if raw["stability"][field] != value:
            mismatches.append(field)
    row.update(collapsed=low, seconds=clocks.get(start), through=clocks.get(verify),
               discrepancies=mismatches, interval_end=None if start is None else start + span,
               regular_plus_final=window(regular, .99, cap, span)[1],
               round_up=sum(a < .99 <= round(a, 4) for _, a in pairs))
    # Remove seed and bookkeeping only. Execution details that affect learning stay in the key.
    key = [cfg["track"], {k:v for k,v in task.items() if k != "split_seed"},
           cfg["model"], cfg["optimizer"], cfg["loss"], cap, span, raw["effective_execution_mode"]]
    row["setting"] = sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return row


# Anchor the two published addition comparisons to raw configurations, not row positions.
ANCHORS = {
    "One layer": ("S3-01_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s101",
                  "S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s101",
                  "S3-04_ctrl_muon_pe5_lr0.10_wd0.50_noclip_s101"),
    "Two layers": ("S4-01A_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75_s101",
                   "S4-01A_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip_s101",
                   "S4-01A_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip_s101"),
}


def matched(rows, ids):
    """Require one observation for each seed per arm, with no silent dropping."""
    arms = []
    for name in ids:
        anchor, = [r for r in rows if r["id"] == name]
        group = sorted((r for r in rows if r["setting"] == anchor["setting"]), key=lambda r:r["seed"])
        if [r["seed"] for r in group] != [101, 102, 103]:
            raise ValueError(f"Incomplete or duplicated comparison {name}")
        arms.append(group)
    return arms


def contrast(candidate, baseline, field):
    """Deletion sensitivity of complete triplets only. Never convert DNF into seconds."""
    if any(r[field] is None for group in (candidate, baseline) for r in group):
        raise ValueError("This sensitivity table requires complete measurements")
    def diff(omit):
        def middle(group):
            return median(r[field] for r in group if r["seed"] != omit)
        return middle(candidate) - middle(baseline)
    return [diff(s) for s in (None, 101, 102, 103)]


def collect():
    """Retain every stage result, including the numerical failure."""
    rows = [reconstruct(p) for p in sorted(ROOT.glob("results/stage*/*.json"))]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicated run identity")
    return rows


if __name__ == "__main__":
    rows = collect()
    for k in ("seed", "truncated", "invalid", "log_agrees", "missing_scheduled", "collapsed", "horizon"):
        print(k, Counter(r[k] for r in rows))
    print("discrepancies", Counter(k for r in rows for k in r["discrepancies"]))
    print("cadence", sum(r["regular_plus_final"] != r["start99"] for r in rows))
    for task, ids in ANCHORS.items():
        a, b, muon = matched(rows, ids)
        for c in (a, b):
            print(task, c[0]["id"], {k:contrast(c, muon, k) for k in ("start99", "seconds", "through")})
    (OUT / "histories.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf8")
