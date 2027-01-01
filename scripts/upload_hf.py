"""Upload trained checkpoints, model cards, and example predictions to Hugging Face Collection.

Global context:
    Uploads trained models into one dedicated Hugging Face Collection with README model
    cards including example model inputs, predictions, and ground truth.
"""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi
from fastgrok.labels import caption, rounded_score


def _independent_record(summary: dict[str, Any], repo: str) -> str:
    """Distinguish a checked history from an independently rescored terminal model."""
    root = Path(__file__).resolve().parents[1]
    folder = root / "results/2027-01-01"
    history = next((r for r in json.loads((folder / "histories.json").read_bytes())
                    if r["id"] == summary["run_id"]), None)
    if history is None or json.loads((root / history["source"]).read_bytes()) != summary:
        return ""
    evidence = next((s for s in json.loads((folder / "scores.json").read_bytes())["runs"]
                     if s["id"] == summary["run_id"]), None)
    note = (f"The [independent review]({repo}/blob/main/reports/reviews/2027-01-01-independent.md) "
            f"reconstructed the threshold decisions from {history['evaluations']:,} evaluations. ")
    if evidence is None:
        note += "The January CPU sample did not include these weights."
    else:
        test = evidence["test"]
        note += (f"A [separate CPU implementation]({repo}/blob/main/scripts/january_scores.py) "
                 f"reproduced {test['correct']:,} correct answers on {test['n']:,} held-out inputs at "
                 f"update {evidence['step']:,}. This checks the final state only.")
    return note + f" See the [seed and monitoring sensitivity checks]({repo}/blob/main/reports/generated/january.md).\n\n"


def build_model_card(summary: dict[str, Any], repo_id: str) -> str:
    """Generate a factual, zero-hand-typed Hugging Face model card from raw result JSON."""
    stab = summary["stability"]
    cfg = summary["config"]
    samples = summary.get("sample_predictions", [])[:8]
    def question(s):
        label = s["prompt"].split(" = ")[0]
        # Archived strings put the first permutation on the left, while code applies it first.
        pair = re.match(r"perm\[(\d+)\] o perm\[(\d+)\]", label)
        if pair:
            return f"apply perm[{pair[1]}] then perm[{pair[2]}]"
        return label
    sample_rows = "\n".join(
        f"| `{question(s)}` | `{s['prediction']}` | `{s['ground_truth']}` | `{rounded_score(s['top3'][0]['prob'])}` | {'OK' if s['correct'] else 'MISS'} |"
        for s in samples
    )
    w95_str = f"{stab['w_sustained_95']:.2f} s" if stab["w_sustained_95"] is not None else "DNF"
    w99_str = f"{stab['w_sustained_99']:.2f} s" if stab["w_sustained_99"] is not None else "DNF"
    t95_str = f"{stab['t_sustained_95']:,}" if stab["t_sustained_95"] is not None else "DNF"
    t99_str = f"{stab['t_sustained_99']:,}" if stab["t_sustained_99"] is not None else "DNF"
    min_post_str = (
        f"{100.0 * stab['post_cross_min_test_acc']:.2f}%"
        if stab["post_cross_min_test_acc"] is not None
        else "N/A"
    )
    repo = "https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer"
    training = cfg["train"]

    def first_held_out(percent: int) -> str:
        """Explain a missing in-budget crossing even when the final model scores well."""
        first = stab[f"t_first_{percent}"]
        if first is not None:
            return f"{first:,}"
        late = next((v["step"] for v in summary["eval_history"]
                     if v["step"] > training["search_budget"] and v["test_acc"] >= percent / 100), None)
        return "never observed" if late is None else f"outside budget at {late:,}"

    low = [v["test_acc"] < .95 for v in summary["eval_history"] if stab["t_first_99"] is not None and v["step"] >= stab["t_first_99"]]
    episodes = sum(x and (i == 0 or not low[i-1]) for i,x in enumerate(low))
    if cfg["model"]["name"] == "power_2l":
        family = ("The archived two-layer baseline uses pre-LayerNorm and adds attention to the raw residual stream. "
                  "[Power et al.](https://github.com/openai/grok/blob/3d64b1d8c1d595dd8ebdb7771998823f1b14c7b3/grok/transformer.py#L201-L236) use post-normalization. "
                  "[Grokfast](https://github.com/ironjr/grokfast/blob/93b2248e351d4bb9e4dda8ac32a6999b8970404b/main.py#L16-L40) adds attention to the normalized input.")
    else:
        family = ("One-layer bias-free transformer with ReLU and no LayerNorm. "
                  "Compare [Nanda et al.](https://arxiv.org/abs/2301.05217) and [Janati et al.](https://arxiv.org/abs/2608.07436).")
    # The paper dates a sustained event at its start. The first possible
    # verification depends on the observation schedule recorded in this run.
    start = stab["t_sustained_99"]
    verification = "No qualifying interval"
    if start is not None:
        end = next(row for row in summary["eval_history"]
                   if row["step"] >= start + training["stability_horizon"])
        verification = f"{end['train_wall_s']:.2f} s at update {end['step']:,}"
    task = cfg["task"]
    rule = {
        "s5_power": "Apply the first permutation and then the second. IDs follow lexicographic order.",
        "mod_div_power": "Divide modulo the prime using a nonzero second operand.",
        "random_label_nanda": "The targets are independent random labels.",
    }.get(task["name"], "Add the operands modulo the table size. A reversed training pair can reveal the same sum.")
    size = task["modulus"] * (task["modulus"] - int(task["name"] == "mod_div_power"))
    cut = int(size * task["train_fraction"])
    tag = task["name"].replace("_", "-")
    return f"""---
license: mit
tags:
  - grokking
  - {tag}
  - {"modular-addition" if tag.startswith("mod-add") else "group-composition" if tag.startswith("s5") else "modular-division" if tag.startswith("mod-div") else "control"}
  - toy-transformer
  - mechanistic-interpretability
  - pytorch
---

# {repo_id}

Trained checkpoint from **Faster Grokking of Modular Addition in Toy Transformers** (Author: Libor "Burny" Burian, Hypercurious Lab; Code: [BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer)).

## Scope and limitations

This is a screening checkpoint for research on small algorithmic tasks. It predicts one token from an ordered operand pair. The answer is withheld. {rule} The held-out split was monitored during development. These observations cannot establish a state-of-the-art result or a causal mechanism.

{family} See the [historical implementation]({repo}/tree/6e787db2fc44dc035f4628dce78a4bab738daaf8/src/fastgrok), [registration]({repo}/blob/main/reports/preregistration.md), [method sources]({repo}/blob/main/reports/literature-review.md), [verification times]({repo}/blob/main/reports/generated/verification.md) and [raw evaluation history](https://huggingface.co/{repo_id}/blob/main/results.json).

{_independent_record(summary, repo)}## Configuration and recorded metrics

- **Run ID:** `{summary['run_id']}` (Stage `{summary['stage']}`, Track `{summary['track']}`)
- **Method:** `{caption(summary['method_label'])}`
- **Task:** `{task['name']}` (element count {task['modulus']}, requested fraction {task['train_fraction']}, batch size {task['batch_size'] or 'full'})
- **Ordered pairs:** {cut:,} training and {size-cut:,} held out
- **Architecture:** `{cfg['model']['name']}` (`layers={cfg['model']['num_layers']}`, `d_model={cfg['model']['d_model']}`, `heads={cfg['model']['num_heads']}`, `params={summary['num_parameters']:,}`)
- **Loss:** `{cfg['loss']['name']}`
- **Seed:** `{cfg['train']['seed']}`
- **T_train99:** `{stab['t_train_99']}`
- **T_first95 / T_first99:** `{first_held_out(95)}` / `{first_held_out(99)}`
- **T_sustained95 / T_sustained99:** `{t95_str}` / `{t99_str}`
- **Recorded training time to start of sustained 95% / 99%:** `{w95_str}` / `{w99_str}` (run average `{summary['ms_per_step']:.3f}` ms/step)
- **Training counter through verification of 99%:** {verification}
- **Checkpoint update:** {summary['steps_executed']:,}
- **Evaluations below 95% after first 99%:** {sum(low)} in {episodes} consecutive episodes (minimum accuracy {min_post_str})
- **Final Train / Test Accuracy:** `{100.0 * stab['final_train_acc']:.2f}%` / `{100.0 * stab['final_test_acc']:.2f}%`

T denotes an update index. T_train99 covers all recorded training evaluations. Eligible first held-out crossings and sustained starts must occur by update {training['search_budget']:,}. A sustained event meets the threshold at every recorded evaluation for {training['stability_horizon']:,} more updates. DNF means no qualifying window. Drops are counted only after an eligible 99% crossing. The counters exclude separate evaluation and diagnostic work. The historical [monitoring schedule]({repo}/blob/main/reports/generated/monitoring.md) could miss transient dips. The final model can differ from the model at the crossing.

Use the [local dashboard]({repo}/blob/main/docs/reproduction.md) with the matching weights and metadata. The score below is the archived top softmax score, without calibration.

## Example held-out model outputs and ground truth

| Input Prompt | Prediction | Ground Truth | Top-1 Prob | Match |
| :--- | :---: | :---: | :---: | :---: |
{sample_rows}
"""


def upload_model_to_collection(
    result_json: Path,
    checkpoint_pt: Path,
    repo_name: str,
    namespace: str = "BurnyCoder",
    collection_title: str = "Faster Grokking of Modular Addition in Toy Transformers",
) -> str:
    """Create/update HF model repo, upload checkpoint + raw JSON + card, and attach to collection."""
    api = HfApi()
    summary = json.loads(result_json.read_text(encoding="utf-8"))
    repo_id = f"{namespace}/{repo_name}"
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    card_bytes = io.BytesIO(build_model_card(summary, repo_id).encode("utf-8"))
    api.upload_file(path_or_fileobj=card_bytes, path_in_repo="README.md", repo_id=repo_id, repo_type="model")
    api.upload_file(path_or_fileobj=str(result_json), path_in_repo="results.json", repo_id=repo_id, repo_type="model")
    api.upload_file(path_or_fileobj=str(checkpoint_pt), path_in_repo="checkpoint.pt", repo_id=repo_id, repo_type="model")
    meta_path = checkpoint_pt.with_suffix(".meta.json")
    if meta_path.exists():
        api.upload_file(path_or_fileobj=str(meta_path), path_in_repo="checkpoint.meta.json", repo_id=repo_id, repo_type="model")

    # Create or locate the single research collection for this project.
    collections = list(api.list_collections(owner=namespace))
    target = next((c for c in collections if c.title == collection_title), None)
    if target is None:
        target = api.create_collection(
            title=collection_title,
            namespace=namespace,
            description="Checkpoints, metrics, and held-out example outputs from Faster Grokking of Modular Addition in Toy Transformers.",
            exists_ok=True,
        )
    api.add_collection_item(
        collection_slug=target.slug,
        item_id=repo_id,
        item_type="model",
        exists_ok=True,
    )
    return f"https://huggingface.co/{repo_id}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload checkpoint + result JSON to Hugging Face Collection.")
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--repo-name", type=str, required=True)
    parser.add_argument("--namespace", type=str, default="BurnyCoder")
    args = parser.parse_args()
    url = upload_model_to_collection(args.result_json, args.checkpoint, args.repo_name, args.namespace)
    print(f"Uploaded to HF Collection: {url}")


if __name__ == "__main__":
    main()
