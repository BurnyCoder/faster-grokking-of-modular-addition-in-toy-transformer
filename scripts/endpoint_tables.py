"""Publish every CPU comparison with its denominators, including negative results."""
import json

from audit_archive import ROOT, REVIEW, PIN


def write_evidence(rows, summary):
    """Use saved measurements. Regeneration needs neither PyTorch execution nor network access."""
    data = ROOT / "results/audit"
    cpu = json.loads((data / "endpoints.json").read_text("utf8"))
    models = cpu["checkpoints"]
    hub = {m["id"]: m for m in json.loads((REVIEW / "hub.json").read_text("utf8"))}
    fft = {r["id"]: r for r in json.loads((data / "fourier.json").read_text("utf8"))}
    by_id = {c["id"]: c for c in models}
    if set(fft) != {i for i in by_id if "reverse_seen" in by_id[i]} or len(by_id) != len(models):
        raise ValueError("Check endpoint coverage before publishing")
    for key, card in hub.items():
        if card["sha256"] != by_id[key]["sha256"] or not card["card_matches"]:
            raise ValueError(f"Unverified public checkpoint {key}")
    differences = sum(any(c[k]["difference"] for k in ("train", "test")) for c in models)
    examples = sum(len(c["example_mismatches"]) for c in models)
    diff = sum(r["archived"] != r["numeric_classes"]["first"] for r in fft.values())
    vocab = sum(r["all_classes"]["first"] != r["numeric_classes"]["first"] for r in fft.values())
    falling = [i for i,r in fft.items() if r["numeric_classes"]["falls_after_pass"]]
    intro = (f"The saved CPU evaluation covered {len(models)} retained final models from {summary['runs']} recorded runs. "
             f"{len(hub)} have [pinned public weights](hub.json). The remaining {len(models)-len(hub)} "
             f"were available locally. There were {differences} models with mismatched train or held-out "
             f"correct counts and {examples} mismatched example decisions.")
    text = ["# Archived CPU checks", "", intro, "",
            f"An independent implementation of the task rules checked {len(cpu['splits'])} splits and "
            f"{cpu['examples']:,} recorded labels and correctness flags. Ordered train/test overlap totaled "
            f"{sum(x['ordered_overlap'] for x in cpu['splits'].values())}. The model forward pass uses the "
            "project code. Counts are integers recovered from the archived proportions and compared with CPU "
            "class decisions. Only the retained endpoints allow prediction checks. An invalid prediction can "
            "still have a consistent correctness flag. See [numerical failure handling](../reviews/technical-audit.md).", "",
            "For addition, columns partition held-out pairs by whether the reversed pair appeared in training. "
            "Each cell is correct / total. This checks one shortcut. Both subsets contributed to the monitored score during selection, "
            "so neither constitutes a new test set. Counts across checkpoints share examples and cannot be pooled "
            "as independent trials.", "",
            "## Fourier diagnostic", "",
            "Group logits by the modular sum s. The discrete Fourier transform of these sums at k gives the "
            "two-dimensional coefficient at (k,k), since the complex phase depends only on the sum. Keep the "
            "constant term, rank conjugate pairs by uncentered power and reconstruct each nonempty prefix. "
            "K95 is the first prefix reaching 95% held-out accuracy. The three entries give the archive, a "
            "complete search over numeric outputs and a complete search including special tokens where present. "
            "A dash means no crossing. A blank comparison means the task is outside this diagnostic.", "",
            f"Across {len(fft)} addition endpoints the exhaustive numeric search differed from the archive "
            f"in {diff} cases. Including special tokens changed the first crossing in {vocab} cases. "
            f"A qualifying prefix was followed by a failing one in {len(falling)} of {len(fft)} numeric searches. "
            "That contradicts the monotonicity assumption used by binary search. The diagnostic uses the "
            "entire grid and cannot establish a learning mechanism or the historical onset of one.", ""]
    for i in falling:
        r = fft[i]
        counts = r["numeric_classes"]["correct"]
        j = next(j for j in range(1,len(counts)) if counts[j-1]*100 >= 95*r["n"] > counts[j]*100)
        text.append(f"* [{i}](../../{rows[i]['source']}) fell from {counts[j-1]}/{r['n']} at {j} pairs "
                    f"to {counts[j]}/{r['n']} at {j+1} pairs.")
    text += ["", "[CPU procedure](../../scripts/check_endpoints.py) · [endpoint records](../../results/audit/endpoints.json) · "
             "[transform](../../scripts/check_fourier.py) · [every prefix](../../results/audit/fourier.json) · "
             "[reproduction](../../docs/reproduction.md)", "",
             "| Run | Weights | Step | Train | Held out | Reversal in train | Reversal absent | K95 |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for c in models:
        i = c["id"]
        public = hub.get(i)
        weights = (f"[public](https://huggingface.co/{public['repo']}/tree/{public['revision']})"
                   if public else "local")
        scores = " | ".join(f"{c[k]['correct']}/{c[k]['n']}" if k in c else "" for k in
                            ("train", "test", "reverse_seen", "reverse_unseen"))
        f = fft.get(i)
        k95 = "" if f is None else " / ".join(str(x) if x is not None else "—" for x in
                    (f["archived"], f["numeric_classes"]["first"], f["all_classes"]["first"]))
        text.append(f"| [{i}](../../{rows[i]['source']}) | {weights} | {c['step']} | {scores} | {k95} |")
    (REVIEW/"endpoints.md").write_text("\n".join(text)+"\n", encoding="utf8")

    status = ["# Progress and remaining experiments", "",
               "## 1 January 2027 · Independent review", "",
               "The [January protocol](january-protocol.md) covered the original histories, selective CPU inference "
               "and publication corrections. See the [checks by run](generated/january.md), "
               "[review and remaining experiments](reviews/2027-01-01-independent.md) and "
               "[public reproduction limits](../docs/reproduction.md#reproduce-the-january-2027-audit). "
               "Omitting a seed can reverse the one-layer step comparison for A. B retained its advantage over "
               "Muon in updates, while Muon retained the lower training counter at verification. These are "
               "development results. No confirmation pair, new study training run or GPU timing was added. "
               "The audit used local CPU resources. No paid compute job or waiting period remains.", "",
              f"## Archived endpoint measurements on {cpu['started'][:10]}", "",
              f"Reconstructed {summary['runs']} screening runs from {summary['evaluations']:,} observations. "
              f"{summary['runs']-summary['failures']} reached the sustained threshold and {summary['failures']} "
              f"did not, including {summary['numerical_failures']} numerical failure. "
              f"{summary['collapsed']} runs dipped below 95% after reaching 99%. "
              "See [archive and historical resource measurements](generated/archive.md).", "",
              "| Recorded stage | Result files |", "|---|---:|"]
    status.extend(f"| [{stage}](experiments/{stage}/experiment.md) | {n} |" for stage,n in summary["stages"].items())
    status += ["", intro.replace("(hub.json)","(generated/hub.json)"), "",
               f"The [local endpoint check](../results/audit/endpoints.json) used PyTorch {cpu['torch']} and "
               f"{cpu['threads']} threads. Its elapsed counter recorded {cpu['elapsed_s']:.2f} seconds. "
               f"The process reported {cpu['cpu_seconds']:.2f} CPU seconds since start and "
               f"{cpu['rss_bytes']/2**20:.1f} MiB resident memory at the end. These measurements exclude the separate "
               "public downloads and Fourier check. No GPU or paid compute was used for the audit. Historical costs "
               "and continuous utilization were not recorded.", "",
               "## Independent verification of the screening records", "",
               "The [new count checks](generated/verification.md) separate first crossings, retained intervals and the time needed to verify them. "
               "See [observation coverage](generated/monitoring.md), the [selective CPU recheck](reviews/method-fidelity.md) and [retraining requirements](reviews/record-verification.md#handoff-for-retraining).", "",
               "## Evidence and next decision", "",
               "The [endpoint table](generated/endpoints.md), [paired contrasts](generated/paired.md), "
               "[manuscript](paper.pdf), [explorer](../docs/index.html) and [independent review](reviews/record-verification.md) "
               "describe screening. On one layer AngularMuown led Muon at onset but had a higher median counter through verification. "
               "On half-table two-layer addition the ranking depends on whether speed means steps or seconds.", "",
               "No research training is active for this audit. No confirmation runs appear in the archive. "
               "The [matrix](runs.md) lists outstanding comparisons and the [handoff](reviews/record-verification.md#handoff-for-retraining) "
               "explains where new training is necessary. A completion date, remaining device hours and cost depend on "
               "the final reference designs and timing measurements. No waiting period is scheduled.", "",
               f"[Earlier status and projections](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer/blob/{PIN}/reports/progress.md) "
               "are preserved for historical context."]
    (ROOT/"reports/progress.md").write_text("\n".join(status)+"\n", encoding="utf8")
