"""Shared publication tables from reconstructed evaluation records and fixed comparison IDs."""
import json
from statistics import median, mean
from scipy.stats import binomtest

from audit_archive import OUT, ROOT, REVIEW
from fastgrok.labels import caption

# Frozen configuration fingerprints from the comparison highlighted at revision 6e787db.
# Select a single configuration per cell. Do not select its best seed after observing outcomes.
CONTRASTS = [
    ("One layer · addition 30%", "00d9f0", "fcfc90", "ff5b09"),
    ("Two layers · addition 50%", "ef7884", "3cb0e2", "3cfcca"),
    ("Two layers · addition 30%", "27b12a", "4c8e65", "fac767"),
    ("Division", "da4668", "229ecf", "64696a"),
    ("Permutation composition", "6e9ed7", "1519bb", "47cda7"),
]
LABELS = ["A · Go-MUON + clip", "B · AngularMuown", "Muon comparison"]
README_LABELS = (
    "**Our recipe A** · GO-MUON + row clipping (prior methods)",
    "**Our recipe B** · AngularMuown (prior optimizer)",
    "**Prior baseline** · Muon",
)


def method_origin(run_id, optimizer, *, control=False):
    """Credit the underlying method separately from the role of this archived setting."""
    # Some Muon baselines have candidate-pool IDs. Use the configured optimizer
    # for authorship and the stage ID only to distinguish Che's two roles.
    if optimizer == "c_muon":
        return "**Our variant** · Liang et al.’s optimizer + prior methods"
    if optimizer == "go_muon" and "_candA_" in run_id:
        return "**Our recipe** · Che’s optimizer + prior methods"
    if optimizer == "angular_muown":
        return "**Our recipe** · Hübler et al.’s optimizer + prior methods"
    # Require explicit credit before adding another method to the public tables.
    author = {
        "adamw": "Loshchilov and Hutter",
        "go_muon": "Che",
        "grokfast_ema": "Lee et al.",
        "lion": "Chen et al.",
        "muon": "Jordan et al.",
        "orthograd_adamw": "Prieto et al.",
        "soap": "Vyas et al.",
    }[optimizer]
    return f"**Our control** · prior optimizer by {author}" if control else f"**Prior baseline** · {author}"


def fmt(x):
    return "DNF" if x is None else f"{x:,}"


def paired(a,b):
    """Exact sign check on non-ties. Conditional on post-selection, descriptive only."""
    if [(r["seed"],r["search"],r["horizon"],r["task"],r["fraction"],r["batch"]) for r in a] != [
            (r["seed"],r["search"],r["horizon"],r["task"],r["fraction"],r["batch"]) for r in b]:
        raise ValueError("Mismatched contrasts")
    delta = [y["restricted"]-x["restricted"] for x,y in zip(a,b)]
    wins = sum(d>0 for d in delta)
    n = sum(d!=0 for d in delta)
    if not n:
        return "all tied | 0.0 | — | —"
    test = binomtest(wins,n)
    ci = test.proportion_ci(method="exact")
    return f"{wins}/{n} | {mean(delta):+,.1f} | {ci.low:.3f}–{ci.high:.3f} | {test.pvalue:.3f}"


class Tables:
    def __init__(self):
        raw = json.loads(OUT.read_text("utf8"))
        self.info = raw["summary"]
        self.rows = {r["id"]:r for r in raw["runs"]}
        self.groups = raw["groups"]
        if self.info["discrepancies"]:
            raise ValueError("Resolve archive discrepancies before publishing")

    def get(self, prefix):
        g, = [g for g in self.groups if g["group"].startswith(prefix)]
        if g["repeated"]:
            raise ValueError("Repeated seed in selected contrast")
        return [self.rows[i] for i in g["ids"]]

    def addition_summary(self, measurements):
        """Compare medians for the two complete addition screens, including follow-up."""
        lines = ["| Addition · training share | Median (↓ lower is better) | Our recipe A | Our recipe B | Muon (prior baseline) |",
                 "|---|---|---:|---:|---:|"]
        horizons = set()
        for task, *keys in CONTRASTS[:2]:
            groups = [self.get(k) for k in keys]
            if any([r["seed"] for r in group] != [101, 102, 103] for group in groups):
                raise ValueError(f"Incomplete screening triplet for {task}")
            if any(measurements[r["id"]]["verified_seconds"] is None for group in groups for r in group):
                raise ValueError(f"Unverified result in the complete comparison for {task}")
            horizons.update(r["horizon"] for group in groups for r in group)
            # Compare the medians across matched seeds using the same baseline as headline().
            updates = [median(r["sustained"] for r in group) for group in groups]
            start = [median(r["wall"] for r in group) for group in groups]
            end = [median(measurements[r["id"]]["verified_seconds"] for r in group) for group in groups]
            for metric, values in (("Updates to sustained 99%", updates),
                                   ("Seconds to that update", start),
                                   ("Seconds through verification", end)):
                cells = []
                for i, value in enumerate(values):
                    shown = fmt(value) if values is updates else f"{value:.2f}"
                    if values is updates and i < 2:
                        difference = value / updates[2] - 1
                        if difference:
                            shown += f" ({abs(difference):.0%} {'fewer' if difference < 0 else 'more'})"
                    cells.append(f"**{shown}**" if value == min(values) else shown)
                lines.append(f"| {task.replace('addition ', '')} | {metric} | " + " | ".join(cells) + " |")
        horizon, = horizons
        lines += ["", f"Verification required at least 99% accuracy at every check for another **{horizon:,} updates**."]
        return "\n".join(lines)

    def headline(self):
        lines = ["| Task | Configuration | Steps to target by seed ↓ | Median steps ↓ | Median seconds ↓ | Runs with collapse ↓ |",
                 "|---|---|---|---:|---:|---:|"]
        checks = ["# Matched screening comparisons", "",
                  "The comparison is the specific Muon setting highlighted in the original summary. The full [configuration table](configurations.md) includes unsuccessful runs and settings tested on fewer seeds. No claim about the best possible baseline follows.",
                  "", "For each matched seed subtract candidate time from Muon time in updates, capping both at the search deadline. Positive differences favor the candidate. A win is a strictly positive difference. The denominator excludes ties. The interval is the [exact 95% binomial interval](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html) for the probability of winning among non-ties under independent sampling and fixed settings. The two-sided sign test uses equal win and loss probabilities. These nominal calculations ignore selection on the same seeds and multiple comparisons. They illustrate the resolution of the sample and cannot establish superiority.", "",
                  "| Task | Candidate | Wins | Mean updates saved | Nominal interval | Nominal p |",
                  "|---|---|---:|---:|---:|---:|"]
        for task,*keys in CONTRASTS:
            a,b,control = [self.get(k) for k in keys]
            for label,credit,cells in zip(LABELS,README_LABELS,(a,b,control),strict=True):
                ts = [r["sustained"] for r in cells]
                ws = [r["wall"] for r in cells]
                mt = fmt(median(ts)) if None not in ts else "unresolved"
                mw = f"{median(ws):.2f}" if None not in ws else "unresolved"
                lines.append(f"| {task} | {credit} | {' / '.join(map(fmt,ts))} | {mt} | {mw} | {sum(r['collapse']>0 for r in cells)}/{len(cells)} |")
                if cells is not control:
                    checks.append(f"| {task} | {label} | {paired(cells,control)} |")
        checks.extend(["", "## Trace each comparison", ""])
        for task,*keys in CONTRASTS:
            for label,k in zip(LABELS,keys):
                sources = " · ".join(f"[{r['seed']}](../../{r['source']})" for r in self.get(k))
                checks.append(f"- {task}, {label} — {sources}")
        (REVIEW/"paired.md").write_text("\n".join(checks)+"\n",encoding="utf8")
        return "\n".join(lines)

    def overview(self):
        s=self.info
        return (f"The archive contains **{s['runs']} screening runs** and {s['evaluations']:,} recorded evaluations. "
                f"Of these runs, **{s['runs']-s['failures']}** met the sustained criterion, **{s['failures']}** did not and "
                f"**{s['collapsed']}** fell below 95% after reaching 99% within budget. Numerical failures account for {s['numerical_failures']} of the non-finishers. A run can recover from a drop in accuracy and later qualify. "
                f"All {s['early']} early stops have a qualifying window. None of the archived runs used confirmation seeds. "
                "The archive supports screening comparisons. It cannot establish a state-of-the-art result.")

    def grouped(self, subset=None, linked=False, for_readme=False):
        wanted = {r["run_id"] for r in subset} if subset is not None else set(self.rows)
        # The README explains the arrows. Keep the standalone archive tables self-contained.
        down = " ↓" if for_readme else ""
        lines = [f"| Task · train share · track | Setting | Seeds | Sustained steps{down} | Budget + window | Restricted mean{down} | Median seconds¹{down} | DNF{down} | Runs with collapse{down} |",
                 "|---|---|---|---|---:|---:|---:|---:|---:|"]
        for g in self.groups:
            rows = [self.rows[i] for i in g["ids"] if i in wanted]
            if not rows:
                continue
            r = rows[0]
            vals = [str(x['seed']) for x in rows]
            if linked:
                vals = [f"[{x['seed']}](../../{x['source']})" for x in rows]
            wall = "—" if any(x["wall"] is None for x in rows) else f"{median(x['wall'] for x in rows):.2f}"
            dup = len({v["seed"] for v in rows}) != len(rows)
            avg = "repeat" if dup else f"{mean(x['restricted'] for x in rows):,.1f}"
            origin = method_origin(r["id"], r["optimizer"]) + " · " if for_readme else ""
            lines.append(f"| {r['task']} · {r['fraction']:.0%} · {r['track']} | {origin}{caption(r['method'])} | {' / '.join(vals)} | "
                         f"{' / '.join(fmt(x['sustained']) for x in rows)} | {r['search']:,} + {r['horizon']:,} | {avg} | {wall} | "
                         f"{sum(x['sustained'] is None for x in rows)} | {sum(x['collapse']>0 for x in rows)} |")
        lines.extend(["","¹ Seconds to the qualifying start are summarized only for groups in which every run qualified. DNF means no recorded sustained crossing within budget. Restricted means count such runs at the search deadline. Repeated settings on one seed do not give independent samples."])
        return "\n".join(lines)

    def write(self, records):
        (REVIEW/"configurations.md").write_text("# All recorded settings\n\n"+self.grouped(linked=True)+"\n",encoding="utf8")
        s = self.info
        arms = [r for r in records if r["track"]=="1A"]
        initial = {}
        for r in arms:
            t = r["config"]["task"]
            first=r["eval_history"][0]
            initial.setdefault((t["name"],t["train_fraction"],t["split_seed"]),set()).add((first["test_acc"],first["test_loss_fp64"]))
        checks = ["# Archive checks", "", self.overview(), "",
                  f"The [reconstruction](../../docs/data/audit.json) contains {len(self.groups)} distinct settings under the specified grouping. "
                  f"{sum(len(g['ids'])==1 for g in self.groups)} have a single run. Only {sum(g['seeds']==[101,102,103] for g in self.groups)} have exactly the full screening triplet. "
                  f"The [archive checks](../../scripts/audit_archive.py) reported {sum(s['discrepancies'].values())} discrepancies in the fields they compare. "
                  "See [observation coverage](monitoring.md) for nonfinite losses, inconsistent gradient summaries and limitations of the historical counters. "
                  f"Matched each saved configuration against its log. Checked {s['logged_evaluations']:,} logged evaluations for accuracy and available training time at the printed precision, plus {s['logged_examples']:,} logged example strings. The logs contain a subset of evaluations and examples and share the trainer that wrote the results. Agreement establishes internal consistency only. "
                  f"Across {len(initial)} Track 1A task, split and seed groups, {sum(len(v)==1 for v in initial.values())} have identical initial held-out accuracy and loss within each group. This supports a common start but cannot establish equality of every weight.", "",
                  "## Replication and missing evidence",""]
        for g in self.groups:
            if g["repeated"]:
                for i in g["ids"]:
                    r=self.rows[i]
                    checks.append(f"- [{i}](../../{r['source']}) first reached 99% at {fmt(r['first'])}. Sustained time was {fmt(r['sustained'])}.")
        checks.extend(["","These runs share a seed and settings. The first is a success and the repeat is a non-finisher. No causal explanation follows from the records. The following logs have no separate current result JSON. Keep them outside the primary denominator and retain them as provenance.", ""])
        checks.extend(f"- [{n}](../../logs/{n})" for n in s["extra_logs"])
        checks.extend(["","## Recorded resource use","",
            f"Summed training counters equal {s['train_hours']:.2f} hours. They exclude evaluation and are neither elapsed project time nor an invoice. "
            f"Maximum reported allocated GPU memory was {max(v['hardware']['gpu_vram_peak_mb'] for v in records):.1f} MiB. "
            f"Maximum sampled process memory was {max(v['hardware']['proc_ram_gb'] for v in records):.2f} GiB. "
            f"Median sampled CPU utilization was {median(v['hardware']['cpu_percent'] for v in records):.1f}%. "
            "Snapshots cannot establish continuous GPU or CPU utilization. No cloud charge was incurred for this CPU audit."])
        from endpoint_tables import write_evidence
        write_evidence(self.rows, self.info)
        (REVIEW/"archive.md").write_text("\n".join(checks)+"\n",encoding="utf8")
