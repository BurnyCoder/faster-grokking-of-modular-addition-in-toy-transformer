"""Reconstruct selected final predictions from raw tensors, independent of fastgrok."""
from hashlib import sha256
from itertools import permutations
import argparse
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/2027-01-01"
SELECTION = OUT / "selection.json"

# Fixed before loading any model. Each pattern must identify exactly one original.
PATTERNS = (
    "S1-01_*", "S3-01_candA_*lr0.04_wd0.25_clip4_s101",
    "S3-01_candA_*lr0.04_wd0.25_noclip_s101",
    "S3-05_candB_angmuown*lr0.10_wd0.50_noclip_s101",
    "S3-00_base_soap_lr3e-3_wd3.0_s101", "S3-04_ctrl_muon*lr0.10_wd0.35_noclip_s101",
    "S3-02_*harmonic_n1_s101", "S3-02_*harmonic_n2_s101",
    "S4-01B_base_muon*lr0.03_wd0.10_alr1e-3_noclip_s102",
    "S4-01B_candA_*lr0.04_wd0.25_alr1e-3_clip1.75_s102",
    "S4-01B_candB_angmuown*lr0.06_wd0.10_alr1e-3_noclip_s102",
    "S4-01B2_*candA*clip1.75_s101", "S4-01B2_*candB*lr0.06_wd0.10_s101",
    "S4-02_s5_candB*lr0.06_wd0.10_s101", "S4-02_moddiv_candA*clip1.75_s101",
)


def selection():
    """Use only the original records and raw model files to construct the manifest."""
    for pattern in PATTERNS:
        path, = ROOT.glob(f"results/stage*/{pattern}.json")
        raw = json.loads(path.read_bytes())
        weight = ROOT / "checkpoints" / raw["stage"] / (path.stem + ".pt")
        yield dict(source=path.relative_to(ROOT).as_posix(), split=raw["config"]["task"],
                   checkpoint=weight.relative_to(ROOT).as_posix(),
                   sha256=sha256(weight.read_bytes()).hexdigest())


def inputs(task):
    """Enumerate operands in row-major order and derive labels by the task definitions."""
    p = task["modulus"]
    a, b = torch.cartesian_prod(torch.arange(p), torch.arange(int(task["name"] == "mod_div_power"), p)).T
    eq = torch.full_like(a, p)
    tokens = [a, b, eq] if task["name"].endswith("nanda") else [a, eq + 1, b, eq]
    if task["name"] == "random_label_nanda":
        rng = torch.Generator().manual_seed(task["split_seed"] + 999_983)
        y = torch.randint(p, (len(a),), generator=rng)
    elif task["name"] == "s5_power":
        group = list(permutations(range(5)))
        ids = {v: i for i, v in enumerate(group)}
        y = torch.tensor([ids[tuple(right[k] for k in left)] for left in group for right in group])
    elif task["name"] == "mod_div_power":
        # Fermat's little theorem for the registered prime.
        y = a * torch.tensor([pow(j, p - 2, p) for j in b.tolist()]) % p
    elif task["name"] in ("mod_add_nanda", "mod_add_power"):
        y = (a + b) % p
    else:
        raise ValueError(f"Unregistered task: {task['name']}")
    order = torch.randperm(len(a), generator=torch.Generator().manual_seed(task["split_seed"]))
    cut = int(len(a) * task["train_fraction"])
    return torch.stack(tokens, 1), y, order[:cut], order[cut:]


def forward(w, x, cfg):
    """Direct masked dot products in float64, without the training or inference API.

    Compare https://arxiv.org/abs/1706.03762 §3.2 and the historical local
    pre-normalization residual order in src/fastgrok/models.py at 6e787db.
    """
    power = cfg["model"]["name"] == "power_2l"
    h = w["token_embeddings.weight" if power else "token_embed.weight"][x]
    h = h + w["position_embeddings.weight" if power else "pos_embed.weight"][:x.size(1)]
    n, t, d = h.shape
    heads = cfg["model"]["num_heads"]
    mask = torch.ones(t, t, dtype=torch.bool).triu(1)

    def affine(x, name):
        return x @ w[name + ".weight"].T + w.get(name + ".bias", 0)

    def norm(x, name):
        return torch.nn.functional.layer_norm(x, (d,), w[name + ".weight"], w[name + ".bias"])

    for i in range(cfg["model"]["num_layers"]):
        key = f"layers.{i}."
        z = norm(h, key + "ln_1") if power else h
        qkv = affine(z, key + "attn.qkv_proj").reshape(n, t, 3, heads, d // heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / (d // heads) ** .5
        ctx = scores.masked_fill(mask, -torch.inf).softmax(-1) @ v
        h = h + affine(ctx.transpose(1, 2).reshape(n, t, d), key + "attn.out_proj")
        z = affine(norm(h, key + "ln_2") if power else h, key + "mlp_in")
        h = h + affine(torch.nn.functional.gelu(z) if power else z.relu(), key + "mlp_out")
    if cfg["loss"]["name"] == "harmonic":
        distance = (h[:, None, -1] - w["unembed.weight"]).norm(dim=-1)
        return -cfg["loss"]["harmonic_exponent"] * distance.clamp_min(1e-8).log()
    return affine(norm(h[:, -1], "ln_f"), "head") if power else affine(h[:, -1], "unembed")


def public_files(manifest):
    """Resolve the public intersection by weight digest after fixing the full sample."""
    from huggingface_hub import hf_hub_download
    by_id = {r["id"]:r for r in json.loads((ROOT / "reports/generated/hub.json").read_bytes())}
    for entry in manifest:
        rid = Path(entry["source"]).stem
        if rid not in by_id:
            print(f"No published model for {rid}")
            continue
        record = by_id[rid]
        if entry["sha256"] != record["sha256"]:
            raise ValueError(f"Different public checkpoint for {rid}")
        files = [Path(hf_hub_download(record["repo"], name, revision=record["revision"],
                                     cache_dir=ROOT / ".cache/hf"))
                 for name in ("checkpoint.pt", "checkpoint.meta.json")]
        yield entry, *files


def score(entry, path, sidecar):
    """Compare exact counts and diagnose commutativity on wholly unseen pairs."""
    raw = json.loads((ROOT / entry["source"]).read_bytes())
    meta = json.loads(sidecar.read_bytes())
    if (meta["config"] != raw["config"] or meta["step"] != raw["steps_executed"]
            or entry["split"] != raw["config"]["task"] or sha256(path.read_bytes()).hexdigest() != entry["sha256"]):
        raise ValueError(f"Unmatched checkpoint metadata: {path}")
    state = torch.load(path, weights_only=True, map_location="cpu")
    w = {name: value.double() for name, value in state.items()}
    task = entry["split"]
    x, y, train, test = inputs(task)
    logits = torch.cat([forward(w, batch, raw["config"]) for batch in x.split(512)])
    if not logits.isfinite().all():
        raise ValueError(f"Nonfinite logits: {path}")
    pred = logits.argmax(1)
    ok = pred == y
    row = dict(id=raw["run_id"], step=meta["step"])
    for name, ids in (("train", train), ("test", test)):
        expected = raw["eval_history"][-1][name + "_acc"] * len(ids)
        row[name] = dict(n=len(ids), correct=int(ok[ids].sum()), expected=round(expected))
    samples = raw["sample_predictions"]
    row["examples"] = len(samples)
    row["disagreements"] = [j for j, s in enumerate(samples) if
                            (s["prediction"], s["ground_truth"]) != (int(pred[test[j]]), int(y[test[j]]))]
    if task["name"].startswith("mod_add"):
        p = task["modulus"]
        # Evaluate both orders once per unordered off-diagonal pair.
        unseen = torch.zeros(p * p, dtype=torch.bool)
        unseen[test] = True
        rev = test % p * p + test // p
        keep = unseen[rev] & (test < rev)
        l, r = test[keep], rev[keep]
        row.update(pairs=len(l), both_correct=int((ok[l] & ok[r]).sum()),
                   inconsistent=int((pred[l] != pred[r]).sum()))
        # Projection onto functions of (a+b) mod p, after subtracting DC.
        # Orthogonality makes this equal to the historical numeric-logit (k,k) share.
        z = logits[:, :p] - logits[:, :p].mean(0)
        means = torch.zeros(p, p, dtype=z.dtype).index_add_(0, y, z) / p
        row["share"] = float(p * means.square().sum() / z.square().sum())
        row["share_error"] = abs(row["share"] - raw["final_fourier"]["family_power_share"])
    print(row, flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--public", action="store_true", help="Only the selected models available on the Hub")
    parser.add_argument("--output", type=Path, default=ROOT / "build/january-scores.json")
    args = parser.parse_args()
    manifest = json.loads(SELECTION.read_bytes()) if args.public else list(selection())
    target = SELECTION if args.freeze else args.output
    if target.exists():
        raise FileExistsError(target)
    if args.freeze:
        payload = manifest
    else:
        if manifest != json.loads(SELECTION.read_bytes()):
            raise ValueError("Selected weights or task changed")
        if torch.version.cuda or torch.version.hip:
            raise RuntimeError("Install the CPU-only wheel")
        files = list(public_files(manifest)) if args.public else [
            (s, ROOT / s["checkpoint"], (ROOT / s["checkpoint"]).with_suffix(".meta.json")) for s in manifest]
        if not files:
            raise ValueError("No matching checkpoints")
        with torch.inference_mode():
            payload = dict(torch=str(torch.__version__), runs=[score(*f) for f in files])
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf8") as file:
        json.dump(payload, file, allow_nan=False, indent=2)
        file.write("\n")
