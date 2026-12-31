"""Verify published artifacts against the archive, then optionally update model cards only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import argparse
import json
from pathlib import Path
import re
from huggingface_hub import HfApi, hf_hub_download

from audit_archive import ROOT, OUT, PIN
from upload_hf import build_model_card

COLLECTION = "BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformers-6b353ef13619b5aadca30a77"
MANIFEST = ROOT / "reports/generated/hub.json"
REPO = "https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer"


def checked_artifacts(repo, lookup):
    """Match the model hash, embedded task, evaluation history, and raw file before publishing."""
    if not repo.startswith("BurnyCoder/fastgrok-"):
        raise ValueError(f"Unknown repository {repo}")
    meta = HfApi().model_info(repo, files_metadata=True)
    files = {f.rfilename:f for f in meta.siblings}
    def fetch(name):
        return Path(hf_hub_download(repo, name, revision=meta.sha, cache_dir=ROOT/".cache/hf"))
    raw = json.loads(fetch("results.json").read_text("utf8"))
    rid = raw["run_id"]
    local = ROOT / lookup[rid]["source"]
    if json.loads(local.read_text("utf8")) != raw:
        raise ValueError(f"Result mismatch for {repo}")
    ckpt = ROOT / "checkpoints" / raw["stage"] / (rid+".pt")
    digest = files["checkpoint.pt"].lfs.sha256
    if not ckpt.exists():
        ckpt = fetch("checkpoint.pt")
    if sha256(ckpt.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Weight mismatch for {repo}")
    if "checkpoint.meta.json" in files:
        side = json.loads(fetch("checkpoint.meta.json").read_text("utf8"))
        if any(side[k] != raw[k] for k in ("run_id","config","eval_history","stability")):
            raise ValueError(f"Metadata mismatch for {repo}")
    old = fetch("README.md").read_text("utf8")
    new = build_model_card(raw, repo)
    return dict(repo=repo,id=rid,sha256=digest,revision=meta.sha,card_matches=old==new), new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Update only cards after validation")
    args = parser.parse_args()
    lookup = {r["id"]:r for r in json.loads(OUT.read_text("utf8"))["runs"]}
    api = HfApi()
    repos = [v.item_id for v in api.get_collection(COLLECTION).items if v.item_type == "model"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pairs = list(pool.map(lambda repo: checked_artifacts(repo, lookup), repos))
    if args.publish:
        for record, card in pairs:
            if not record["card_matches"]:
                commit = api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md",
                    repo_id=record["repo"], parent_commit=record["revision"],
                    commit_message="Distinguish screening from confirmation and correct evaluation context",
                    commit_description="Link the original result, distinguish sampled collapse episodes from individual evaluations and separate inputs from labels. Retain the checkpoint, training metadata and raw metrics.")
                print(record["repo"],commit.oid,flush=True)
        return
    MANIFEST.write_text(json.dumps([r for r,_ in pairs], indent=2)+"\n", encoding="utf8")
    print(f"Matched {len(pairs)} models. Current cards: {sum(r['card_matches'] for r,_ in pairs)}")


if __name__ == "__main__":
    main()
