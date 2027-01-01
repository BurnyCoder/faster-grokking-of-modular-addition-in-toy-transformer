"""Refresh the January evidence from raw histories and frozen selective CPU outputs."""
from pathlib import Path
import json

from january import ANCHORS, ROOT, OUT, collect, contrast, matched


def load():
    """Keep prior audit-derived files out of the computation."""
    rows = json.loads((OUT / "histories.json").read_bytes())
    scores = json.loads((OUT / "scores.json").read_bytes())["runs"]
    chosen = json.loads((OUT / "selection.json").read_bytes())
    if [Path(s["source"]).stem for s in chosen] != [s["id"] for s in scores]:
        raise ValueError("Selected checkpoints changed")
    return rows, scores


def differences(rows):
    """Generate the table shared by the paper and the machine-readable appendix."""
    for task, ids in ANCHORS.items():
        a, b, muon = matched(rows, ids)
        for label, candidate in (("A", a), ("B", b)):
            for name, field in (("Updates", "start99"), ("Start (s)", "seconds"), ("Verified (s)", "through")):
                delta = contrast(candidate, muon, field)
                fmt = "+,.0f" if field == "start99" else "+,.2f"
                yield [task, label, name, *(format(v, fmt) for v in delta)]


def summary(rows, scores):
    """Disclose coverage and a concrete negative result without hard-coding outcomes."""
    if any(r["discrepancies"] or not r["log_agrees"] or r["missing_scheduled"] for r in rows):
        raise ValueError("Investigate the record disagreement before publication")
    if any(s["disagreements"] or s.get("share_error", 0) > 1e-5 or
           any(s[k]["correct"] != s[k]["expected"] for k in ("train", "test")) for s in scores):
        raise ValueError("Investigate the independent score disagreement before publication")
    harmonic, = [s for s in scores if "harmonic_n1_" in s["id"]]
    changed = [r for r in rows if r["regular_plus_final"] != r["start99"]]
    extra = sum(r["start99"] is None for r in changed)
    return (
        f"Reconstruction of {len(rows):,} histories ({sum(r['evaluations'] for r in rows):,} evaluations) "
        f"reproduced the recorded starts at both thresholds. All {sum(r['logged'] for r in rows):,} "
        "printed accuracy pairs matched at log precision. Each history includes the scheduled checks through its last update.",
        f"All {len(scores)} selected checkpoints reproduced the final training and held-out correct counts and "
        f"all {sum(s['examples'] for s in scores)} saved example decisions and labels. "
        f"The {sum('pairs' in s for s in scores)} addition models reproduced the diagonal power share "
        f"within {max(s.get('share_error', 0) for s in scores):.2g} absolute error.",
        f"For the Harmonic model with exponent one, {harmonic['share']:.1%} of score variation "
        f"followed the modular sum, yet only {harmonic['test']['correct'] / harmonic['test']['n']:.1%} "
        f"of held-out answers were correct. Swapping the operands changed its answer for "
        f"{harmonic['inconsistent']:,} of {harmonic['pairs']:,} pairs with both orders unseen. "
        f"It got both orders right for only {harmonic['both_correct']:,} pairs.",
        f"Removing checks outside the regular schedule while keeping the final observation changed "
        f"{len(changed)} qualifying starts. This would give {extra} non-finishers an apparent success "
        f"and change the start among existing successes in {len(changed)-extra} case. "
        "This post hoc check holds stopping times fixed.",
    )


def write():
    """Build the public evidence table and fail on hidden changes to the archive."""
    rows, scores = load()
    if collect() != rows:
        raise ValueError("Rerun scripts/january.py and review the differences")
    coverage, counts, example, cadence = summary(rows, scores)
    lookup = {r["id"]:r for r in rows}

    def source(rid):
        return f"[{rid}](../../{lookup[rid]['source']})"

    lines = ["# Independent checks on the screening archive", "",
             "[Protocol](../january-protocol.md) · [Review](../reviews/2027-01-01-independent.md) · "
             "[Histories and log names](../../results/2027-01-01/histories.json) · "
             "[Selected checkpoints](../../results/2027-01-01/selection.json) · "
             "[CPU scores](../../results/2027-01-01/scores.json)", "", coverage, "",
             "The log is a subset of the JSON. In the complete histories, "
             f"{sum(r['round_up'] for r in rows)} below-threshold test scores round to 99.00%. "
             "All decisions use the stored accuracy before rounding. "
             f"{sum(r['invalid'] for r in rows)} run had nonfinite losses and remains a failure. "
             f"{sum(r['truncated'] for r in rows)} runs stopped before their planned total. "
             f"{sum(r['verified99']==r['end'] for r in rows)} ended at verification. "
             "No later stability can be inferred.", "",
             "## Sensitivity to individual seeds", "",
             "Each entry subtracts the selected Muon median from the recipe median. Negative favors the recipe. "
             "Each omission removes that seed from both methods and averages the two remaining observations "
             "within each method. The configurations stay fixed. These are sensitivity checks, not confidence intervals. "
             "Seconds exclude separate evaluation and diagnostic work.", "",
             "| Addition | Recipe | Quantity | All | Omit 101 | Omit 102 | Omit 103 |",
             "|---|---|---|---:|---:|---:|---:|"]
    lines.extend("| " + " | ".join(row) + " |" for row in differences(rows))
    for label, ids in ANCHORS.items():
        for name, group in zip(("A", "B", "Muon"), matched(rows, ids), strict=True):
            lines.extend(["", f"**{label} · {name}** " + " · ".join(source(r["id"]) for r in group)])
    lines.extend(["", "## Effect of observation frequency", "", cadence, "",
                  "Keep checks at multiples of 10 through update 2,000 and multiples of 50 thereafter, "
                  "plus the terminal row. This post hoc diagnostic removes observed information. It cannot "
                  "estimate how many additional failures continuous testing would have detected.", "",
                  "| Affected run | All recorded checks | Regular plus final |", "|---|---:|---:|"])
    for r in rows:
        if r["regular_plus_final"] != r["start99"]:
            lines.append(f"| {source(r['id'])} | {r['start99'] if r['start99'] is not None else 'DNF'} | {r['regular_plus_final']} |")
    lines.extend(["", "## Independent predictions and swaps", "", counts, "", example, "",
                  "Each addition pair here has distinct operands. Count the unordered pair once, only when both orders "
                  "were held out. The last column reports changes in the predicted class after swapping. "
                  "Agreement can include two identical wrong answers. The power statistic uses the original "
                  "numeric answer classes. Accuracy uses every output class. The Muon control with decay 0.35 "
                  "is separate from the selected one-layer setting with decay 0.50.", "",
                  "| Run | Correct / held out | Diagonal share | Both correct / pairs | Changed |",
                  "|---|---:|---:|---:|---:|"])
    for s in scores:
        cols = (f"{s['share']:.2%} | {s['both_correct']:,}/{s['pairs']:,} | {s['inconsistent']:,}"
                if "share" in s else "— | — | —")
        lines.append(f"| {source(s['id'])} | {s['test']['correct']:,}/{s['test']['n']:,} | {cols} |")
    (ROOT / "reports/generated/january.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    return (f"The final correct counts matched for all {len(scores)} selected models. "
            "The Fourier check also shows why a pattern in the scores can be misleading. " + example)
