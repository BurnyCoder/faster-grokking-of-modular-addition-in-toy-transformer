"""Rebuild labels and ordered splits, then score saved endpoints on CPU.

Reference for the split RNG and safe weight loading:
https://docs.pytorch.org/docs/stable/generated/torch.randperm.html
https://docs.pytorch.org/docs/stable/generated/torch.load.html
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="-1", FASTGROK_DEVICE="cpu")
import argparse
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import time

import torch
import psutil
from audit_archive import ROOT, OUT
from fastgrok.config import ExperimentConfig
from fastgrok.data import build_dataset
from fastgrok.models import build_model


@lru_cache(maxsize=32)
def reference(name, p, frac, seed):
    """Enumerate mathematical operands and labels independently of the training builder."""
    pairs = list(product(range(p), range(int(name=="mod_div_power"), p)))
    if name.startswith("s5"):
        perm = list(permutations(range(5)))
        idx = {x:i for i,x in enumerate(perm)}
        y = [idx[tuple(perm[b][j] for j in perm[a])] for a,b in pairs]
    elif name == "mod_div_power":
        y = [a * pow(b,p-2,p) % p for a,b in pairs]
    elif name == "random_label_nanda":
        y = torch.randint(p, (len(pairs),), generator=torch.Generator().manual_seed(seed+999983)).tolist()
    elif name.startswith("mod_add"):
        y = [(a+b)%p for a,b in pairs]
    else:
        raise ValueError(f"Unregistered task {name}")
    x = [[a,p+1,b,p] if name.endswith("power") else [a,b,p] for a,b in pairs]
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    cut = int(len(order)*frac)
    tr, te = order[:cut], order[cut:]
    seen = {pairs[i] for i in tr.tolist()}
    if any(pairs[i] in seen for i in te.tolist()) or len(set(pairs)) != len(y):
        raise ValueError("Duplicate ordered pair")
    reverse = torch.tensor([pairs[i][::-1] in seen for i in te.tolist()])
    return torch.tensor(x), torch.tensor(y), tr, te, reverse


def check_split(cfg, samples, splits):
    """Test exact samples, partition order and denominators on every distinct split."""
    t = cfg.task
    key = f"{t.name}-{t.modulus}-{t.train_fraction}-{t.split_seed}"
    x,y,tr,te,reverse = reference(t.name,t.modulus,t.train_fraction,t.split_seed)
    if key not in splits:
        bundle = build_dataset(t, torch.device("cpu"))
        for a,b in [(bundle.all_inputs,x),(bundle.all_targets,y),(bundle.train_inputs,x[tr]),
                    (bundle.train_targets,y[tr]),(bundle.test_inputs,x[te]),(bundle.test_targets,y[te])]:
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        splits[key] = dict(train=len(tr),test=len(te),ordered_overlap=0,
                           reverse_in_train=int(reverse.sum()),split_sha256=sha256(te.numpy().tobytes()).hexdigest())
    for i, sample in enumerate(samples):
        v = int(y[te[i]])
        if v != sample["ground_truth"] or (v==sample["prediction"]) != sample["correct"]:
            raise ValueError(f"Example mismatch in {cfg.run_id} at {i}")
    return key,x,y,tr,te,reverse


@torch.inference_mode()
def score(path, cfg, raw, split):
    """Compute class decisions independently. Harmonic scores rank Euclidean distances."""
    key,x,y,tr,te,reverse = split
    p = cfg.task.modulus
    classes = p+2 if cfg.task.name.endswith("power") and cfg.task.power_exact_vocab_logits else p
    model = build_model(cfg.model, p+x.size(1)-2, classes, x.size(1),torch.device("cpu"))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    if sum(w.numel() for w in model.parameters()) != raw["num_parameters"]:
        raise ValueError(f"Parameter count mismatch for {path.name}")
    decisions = []
    for batch in x.split(512):
        if cfg.loss.name == "harmonic":
            _, aux = model(batch, return_aux=True)
            # Direct squared differences independently verify nearest prototypes.
            logits = -(aux.final_hidden.double()[:, None] - model.unembed.weight.double()).square().sum(-1)
        else:
            logits = model(batch)
        if not torch.isfinite(logits).all():
            raise ValueError(f"Nonfinite scores for {path.name}")
        decisions.append(logits.argmax(dim=-1))
    predictions = torch.cat(decisions)
    ok = predictions == y
    result = dict(id=cfg.run_id,split=key,step=raw["steps_executed"],sha256=sha256(path.read_bytes()).hexdigest())
    for label,idx in (("train",tr),("test",te)):
        recorded = round(raw["stability"]["final_"+label+"_acc"]*len(idx))
        result[label] = dict(n=len(idx),correct=int(ok[idx].sum()),archived_correct=recorded,
                             difference=int(ok[idx].sum())-recorded)
    if cfg.task.name.startswith("mod_add"):
        for name, mask in (("reverse_seen",reverse),("reverse_unseen",~reverse)):
            result[name] = dict(n=int(mask.sum()),correct=int(ok[te][mask].sum()))
    result["example_mismatches"] = [i for i,s in enumerate(raw["sample_predictions"])
                                    if int(predictions[te[i]])!=s["prediction"]]
    return result


def public_path(item):
    """Use exactly the archived revision, even if the public card later changes."""
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(item["repo"], "checkpoint.pt", revision=item["revision"],
                                cache_dir=ROOT/".cache/hf"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public",action="store_true",help="Fetch and score only the pinned public weights")
    args = parser.parse_args()
    if torch.version.cuda is not None or torch.version.hip is not None:
        raise RuntimeError("Use the CPU-only environment in docs/reproduction.md")
    start = time.monotonic()
    hub = {m["id"]:m for m in json.loads((ROOT/"reports/generated/hub.json").read_text("utf8"))}
    splits, records, samples = {}, [], 0
    run_time = datetime.now(timezone.utc)
    log = ROOT/"logs"/run_time.strftime("cpu-checks-%Y%m%dT%H%M%SZ.log")
    log.parent.mkdir(exist_ok=True)
    for row in json.loads(OUT.read_text("utf8"))["runs"]:
        raw = json.loads((ROOT/row["source"]).read_text("utf8"))
        cfg = ExperimentConfig.from_dict(raw["config"])
        split = check_split(cfg,raw["sample_predictions"],splits)
        samples += len(raw["sample_predictions"])
        path = ROOT/"checkpoints"/cfg.stage/(cfg.run_id+".pt")
        if args.public:
            if cfg.run_id not in hub:
                continue
            path = public_path(hub[cfg.run_id])
        elif not path.exists():
            continue
        else:
            meta = json.loads(path.with_suffix(".meta.json").read_text("utf8"))
            if meta["step"] != raw["steps_executed"] or any(meta[k]!=raw[k] for k in ("config","eval_history","stability")):
                raise ValueError(f"Mismatched endpoint metadata for {cfg.run_id}")
        record = score(path,cfg,raw,split)
        if cfg.run_id in hub and record["sha256"] != hub[cfg.run_id]["sha256"]:
            raise ValueError(f"Public weight mismatch for {cfg.run_id}")
        records.append(record)
        message = f"{datetime.now(timezone.utc).isoformat()} {json.dumps(record)}"
        print(message,flush=True)
        with log.open("a",encoding="utf8") as f:
            print(message,file=f)
    if not records or (args.public and len(records)!=len(hub)):
        raise ValueError("Missing models. Use --public to download the public subset.")
    memory = psutil.Process().memory_info()
    output = dict(started=run_time.isoformat(),torch=torch.__version__,threads=torch.get_num_threads(),
                  cpu_seconds=time.process_time(),elapsed_s=time.monotonic()-start,
                  rss_bytes=memory.rss,splits=splits,examples=samples,checkpoints=records)
    file = ROOT/"build"/("public-check.json" if args.public else "local-check.json")
    file.parent.mkdir(exist_ok=True,parents=True)
    file.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
    print(f"Checked {len(splits)} splits, {samples} sample labels and {len(records)} models.")


if __name__=="__main__":
    main()
