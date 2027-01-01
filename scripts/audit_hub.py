"""Verify published artifacts against the archive, then optionally update model cards only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

from audit_archive import ROOT, OUT
from upload_hf import build_model_card

COLLECTION = "BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformers-6b353ef13619b5aadca30a77"
MANIFEST = ROOT / "reports/generated/hub.json"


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
    side = json.loads(fetch("checkpoint.meta.json").read_text("utf8"))
    if side["step"] != raw["steps_executed"] or any(
        side[k] != raw[k] for k in ("run_id","config","eval_history","stability")
    ):
        raise ValueError(f"Metadata mismatch for {repo}")
    # Hash the bytes at this exact Hub revision so offline tests can detect
    # changes to the card generator even when the weights stay identical.
    old = fetch("README.md").read_bytes()
    new = build_model_card(raw, repo)
    return dict(repo=repo, id=rid, sha256=digest, revision=meta.sha,
                card_sha256=sha256(old).hexdigest(), card_matches=old == new.encode("utf8")), new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true", help="Update only cards after validation")
    mode.add_argument("--check", action="store_true", help="Require a matching ledger without rewriting it")
    args = parser.parse_args()
    lookup = {r["id"]:r for r in json.loads(OUT.read_text("utf8"))["runs"]}
    api = HfApi()
    repos = [v.item_id for v in api.get_collection(COLLECTION).items if v.item_type == "model"]
    pinned = json.loads(MANIFEST.read_bytes())
    if sorted(repos) != sorted(r["repo"] for r in pinned):
        raise ValueError("Review collection membership before changing the published set")
    with ThreadPoolExecutor(max_workers=4) as pool:
        pairs = list(pool.map(lambda repo: checked_artifacts(repo, lookup), repos))
    current = [r for r, _ in pairs]
    original = {r["repo"]: (r["id"], r["sha256"]) for r in pinned}
    if any((r["id"], r["sha256"]) != original[r["repo"]] for r in current):
        raise ValueError("Run or checkpoint identity changed")
    if args.check:
        if current != pinned or not all(r["card_matches"] for r in current):
            raise ValueError("Hub revisions or cards differ from the ledger and generator")
    elif args.publish:
        for record, card in pairs:
            if not record["card_matches"]:
                commit = api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md",
                    repo_id=record["repo"], parent_commit=record["revision"],
                    commit_message="Distinguish history reconstruction from selective CPU verification",
                    commit_description="Link the sensitivity analysis and report per-model coverage of the January checks. Keep weights, metadata, examples and raw results intact.")
                print(record["repo"],commit.oid,flush=True)
        return
    else:
        MANIFEST.write_text(json.dumps(current, indent=2)+"\n", encoding="utf8")
    print(f"Matched {len(pairs)} models. Current cards: {sum(r['card_matches'] for r,_ in pairs)}")


if __name__ == "__main__":
    main()
