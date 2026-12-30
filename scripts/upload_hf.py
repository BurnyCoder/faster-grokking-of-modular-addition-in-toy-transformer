"""Upload trained checkpoints, model cards, and example predictions to Hugging Face Collection.

Global context:
    Per workspace rules (`03-git-testing-environment.md`), uploads trained models into
    one dedicated Hugging Face Collection under `BurnyCoder` with complete README model
    cards including example model inputs, predictions, and ground truth.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi


def build_model_card(summary: dict[str, Any], repo_id: str) -> str:
    """Generate a factual, zero-hand-typed Hugging Face model card from raw result JSON."""
    stab = summary["stability"]
    cfg = summary["config"]
    samples = summary.get("sample_predictions", [])[:8]
    sample_rows = "\n".join(
        f"| `{s['prompt']}` | `{s['prediction']}` | `{s['ground_truth']}` | `{s['top3'][0]['prob']:.4f}` | {'OK' if s['correct'] else 'MISS'} |"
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
    notes_line = f"- **Notes / Provenance:** {cfg.get('notes', '')}\n" if cfg.get("notes") else ""
    return f"""---
license: mit
tags:
  - grokking
  - modular-addition
  - toy-transformer
  - mechanistic-interpretability
  - pytorch
---

# {repo_id}

Trained checkpoint from **Faster Grokking of Modular Addition in Toy Transformers** (Author: Libor "Burny" Burian, Hypercurious Lab; Code: [BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer)).

## Configuration & Verified Metrics

- **Run ID:** `{summary['run_id']}` (Stage `{summary['stage']}`, Track `{summary['track']}`)
- **Method:** `{summary['method_label']}`
{notes_line}- **Task:** `{cfg['task']['name']}` (`modulus={cfg['task']['modulus']}`, `train_fraction={cfg['task']['train_fraction']}`, `batch_size={cfg['task']['batch_size']}`)
- **Architecture:** `{cfg['model']['name']}` (`layers={cfg['model']['num_layers']}`, `d_model={cfg['model']['d_model']}`, `heads={cfg['model']['num_heads']}`, `params={summary['num_parameters']:,}`)
- **Loss:** `{cfg['loss']['name']}`
- **Seed:** `{cfg['train']['seed']}`
- **T_train99:** `{stab['t_train_99']}`
- **T_first95 / T_first99:** `{stab['t_first_95']}` / `{stab['t_first_99']}`
- **T_sustained95 / T_sustained99:** `{t95_str}` / `{t99_str}`
- **Wall-Clock to Sustained 95% / 99%:** `{w95_str}` / `{w99_str}` (`{summary['ms_per_step']:.3f}` ms/step)
- **Post-Crossing Collapses (<95%):** `{stab['collapse_count_after_99']}` (min post-crossing test acc `{min_post_str}`)
- **Final Train / Test Accuracy:** `{100.0 * stab['final_train_acc']:.2f}%` / `{100.0 * stab['final_test_acc']:.2f}%`

## Example Held-Out Model Outputs vs. Ground Truth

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
