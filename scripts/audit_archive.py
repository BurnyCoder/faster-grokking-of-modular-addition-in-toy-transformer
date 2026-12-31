"""Independent, model-free reconstruction. Never consume a leaderboard as evidence."""
from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
import json
import math
import re
from pathlib import Path
from statistics import median, mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/data/audit.json"
REVIEW = ROOT / "reports/generated"
PIN = "6e787db2fc44dc035f4628dce78a4bab738daaf8"


def reconstruct(history, budget, horizon):
    """A crossing is valid if the next subthreshold sample lies beyond the closed window."""
    steps = [v["step"] for v in history]
    if not steps or steps[0] != 0 or steps != sorted(set(steps)):
        raise ValueError("Missing or repeated evaluation step")
    train = next((v["step"] for v in history if v["train_acc"] >= .99), None)
    out = dict(t_train_99=train, final_train_acc=history[-1]["train_acc"],
               final_test_acc=history[-1]["test_acc"])
    for q in (95, 99):
        below = [v["step"] for v in history if v["test_acc"] < q/100]
        eligible = [v for v in history if v["step"] <= budget and v["test_acc"] >= q/100]
        first = eligible[0] if eligible else {}
        good = {}
        for v in eligible:
            end = v["step"] + horizon
            j = bisect_left(below, v["step"])
            if end <= steps[-1] and (j == len(below) or below[j] > end):
                good = v
                break
        out[f"t_first_{q}"] = first.get("step")
        out[f"t_sustained_{q}"] = good.get("step")
        out[f"w_sustained_{q}"] = good.get("train_wall_s")
        out[f"rmst_{q}"] = good.get("step", budget)
    start, event = out["t_first_99"], out["t_sustained_99"]
    after = [v for v in history if start is not None and v["step"] >= start]
    within = [v for v in after if v["step"] <= start + horizon]
    low = [v["test_acc"] < .95 for v in after]
    return dict(out, w_first_99=first.get("train_wall_s"), dnf_tr=train is None,
                dnf_te=train is not None and event is None,
                delay_99=event-train if train is not None and event is not None else None,
                post_cross_min_test_acc=min((v["test_acc"] for v in after), default=None),
                horizon_min_test_acc=min((v["test_acc"] for v in within), default=None),
                collapsed=any(low), collapse_count_after_99=sum(low),
                collapse_episodes_after_99=sum(key for key, _ in groupby(low)),
                horizon_collapse_count=sum(v["test_acc"] < .95 for v in within))


def failure_step(history):
    """Keep the original non-finisher but never publish argmax scores from NaN logits."""
    return next((v["step"] for v in history if not all(
        math.isfinite(v[k]) for k in ("train_loss_fp64","test_loss_fp64"))),None)


def check_log(text, record):
    """Compare every logged evaluation and prediction at the precision written by the trainer."""
    errors = []
    config, _ = json.JSONDecoder().raw_decode(text.split(" | Config: ",1)[1])
    if config != record["config"]:
        errors.append("log_config")
    entries = re.findall(r" \| step=(\d+) (?:\(ep=.*?\) \| wall=(.*?)s )?\| train_acc=(\S+) test_acc=(\S+)", text)
    if not entries or len(entries) != text.count("train_acc="):
        errors.append("log_coverage")
    history = {r["step"]:r for r in record["eval_history"]}
    for step,wall,train,test in entries:
        v = history.get(int(step))
        if (v is None or (train,test) != (format(v["train_acc"],".4f"), format(v["test_acc"],".4f"))
                or (wall and wall != format(v["train_wall_s"],".3f"))):
            errors.append("log_measurement")
            break
    samples = re.findall(r" \| Sample: (.*)", text)
    if not samples or samples != [s["formatted"] for s in record["sample_predictions"][:len(samples)]]:
        errors.append("log_examples")
    return len(entries),len(samples),errors


def summarize(path):
    """Retain the complete configuration identity while excluding seed and human labels."""
    raw = path.read_bytes()
    r = json.loads(raw)
    c = r["config"]
    t, task, opt = c["train"], c["task"], c["optimizer"]
    b, h = t["search_budget"], t["stability_horizon"]
    history = r["eval_history"]
    failure = failure_step(history)
    m = reconstruct(history, b, h)
    differences = [k for k, v in r["stability"].items() if k not in m or v != m[k]]
    steps = {v["step"] for v in history}
    end = r["steps_executed"]
    if max(steps) != end or r["run_id"] != path.stem:
        differences.append("identity_or_endpoint")
    if any(not (0 <= v[key] <= 1) for v in history for key in ("test_acc", "train_acc")):
        differences.append("accuracy_range")
    if any(a["train_wall_s"] > z["train_wall_s"] for a, z in zip(history, history[1:])):
        differences.append("clock")
    if any(i not in steps for i in range(10, end+1, 10) if i <= 2000 or i % 50 == 0):
        differences.append("cadence")
    log = ROOT / r["log_path"].replace("\\", "/")
    text = log.read_text(encoding="utf-8")
    if path.stem not in text:
        differences.append("log")
    entries, samples, errors = check_log(text, r)
    differences.extend(errors)
    if t["seed"] != task["split_seed"]:
        differences.append("split_seed")
    spec = {k:c[k] for k in ("track", "loss", "model", "optimizer")}
    spec.update(task=dict(task, split_seed=None), budget=b, horizon=h, mode=r["effective_execution_mode"])
    key = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    return dict(id=r["run_id"], stage=r["stage"], track=r["track"], task=task["name"],
                modulus=task["modulus"], fraction=task["train_fraction"], batch=task["batch_size"],
                seed=t["seed"], method=r["method_label"], optimizer=opt["name"], loss=c["loss"]["name"],
                search=b, horizon=h, first=m["t_first_99"], sustained=m["t_sustained_99"],
                wall=m["w_sustained_99"], train=m["t_train_99"], collapse=m["collapse_episodes_after_99"],
                final=m["final_test_acc"] if failure is None else None, numerical_failure_step=failure,
                steps=end, source=path.relative_to(ROOT).as_posix(),
                discrepancies=differences, group=key, restricted=m["rmst_99"], evaluations=len(steps),
                triggers=sum(x["trigger"]=="train_drop" for x in history), log=log.name,
                logged_evaluations=entries, logged_examples=samples,
                stopped_early=end < b+h, train_seconds=r["total_train_wall_s"],
                sha256=sha256(raw.replace(b"\r\n",b"\n")).hexdigest())


def aggregate(rows):
    """Independent seeds are the replication units. Repeated cells require explicit resolution."""
    sets = defaultdict(list)
    for r in rows:
        sets[r["group"]].append(r)
    groups = []
    for key, cells in sets.items():
        cells.sort(key=lambda r:r["seed"])
        seeds = [r["seed"] for r in cells]
        ranks = [r["sustained"] if r["sustained"] is not None else r["search"]+1 for r in cells]
        groups.append(dict(group=key, ids=[r["id"] for r in cells], seeds=seeds,
                           repeated=len(seeds)!=len(set(seeds)), failures=sum(r["sustained"] is None for r in cells),
                           restricted_mean=mean(r["restricted"] for r in cells), rank_median=median(ranks),
                           median=median(ranks) if sum(r["sustained"] is not None for r in cells)>len(cells)/2 else None,
                           median_wall=median(r["wall"] for r in cells) if all(r["wall"] is not None for r in cells) else None))
    return groups


def main():
    rows = [summarize(path) for path in sorted(ROOT.glob("results/stage*/*.json"))]
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate run ID")
    groups = aggregate(rows)
    extra = sorted({p.name for p in ROOT.glob("logs/S*.log")} - {r["log"] for r in rows})
    summary = dict(runs=len(rows), stages=Counter(r["stage"] for r in rows),
                   logged_evaluations=sum(r["logged_evaluations"] for r in rows),
                   logged_examples=sum(r["logged_examples"] for r in rows),
                   numerical_failures=sum(r["numerical_failure_step"] is not None for r in rows),
                   seeds=Counter(r["seed"] for r in rows), horizons=Counter(r["horizon"] for r in rows),
                   evaluations=sum(r["evaluations"] for r in rows), early=sum(r["stopped_early"] for r in rows),
                   failures=sum(r["sustained"] is None for r in rows),
                   collapsed=sum(bool(r["collapse"]) for r in rows),
                   pre_train=sum(r["sustained"] is not None and (r["train"] is None or r["train"] >= r["sustained"]) for r in rows),
                   train_hours=sum(r["train_seconds"] for r in rows)/3600,
                   discrepancies=Counter(k for r in rows for k in r["discrepancies"]), extra_logs=extra)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(dict(revision=PIN, summary=summary, runs=rows, groups=groups),
                              ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return rows, groups


if __name__ == "__main__":
    main()
