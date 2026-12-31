"""Reevaluate only retained Harmonic controls with potentially ambiguous distances."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="-1", FASTGROK_DEVICE="cpu")
import torch

from fastgrok.config import ExperimentConfig
from fastgrok.losses import harmonic_logits
from fastgrok.models import build_model

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def compare(raw_path: Path) -> dict:
    """Compare decoders on identical hidden vectors, including a direct float64 reference."""
    raw = json.loads(raw_path.read_text(encoding="utf8"))
    cfg = ExperimentConfig.from_dict(raw["config"])
    task, p = cfg.task, cfg.task.modulus
    if task.name != "mod_add_nanda" or cfg.loss.name != "harmonic" or cfg.run_id != raw_path.stem:
        raise ValueError(f"Unexpected control in {raw_path}")
    path = ROOT / "checkpoints" / cfg.stage / f"{cfg.run_id}.pt"
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf8"))
    if raw["config"] != meta["config"] or raw["steps_executed"] != meta["step"]:
        raise ValueError(f"Different configuration or step in {path}")
    model = build_model(cfg.model, p + 1, p, 3, torch.device("cpu"))
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.eval()
    # Row-major ordered pairs and the split seed come from the original experiment.
    order = torch.randperm(p * p, generator=torch.Generator().manual_seed(task.split_seed))
    a, b = order // p, order % p
    inputs = torch.stack([a, b, torch.full_like(a, p)], dim=1)
    answers = (a + b) % p
    weight = model.unembed.weight
    predictions = []
    for batch in inputs.split(256):
        _, aux = model(batch, return_aux=True)
        h = aux.final_hidden
        # PyTorch's default can round distinct squared distances to zero.
        # https://docs.pytorch.org/docs/2.11/generated/torch.cdist.html
        legacy = torch.cdist(h, weight).clamp_min(1e-8).argmin(-1)
        direct = harmonic_logits(h, weight, cfg.loss.harmonic_exponent).argmax(-1)
        # Baek et al. Eq. 2, https://arxiv.org/pdf/2502.01628. Positive
        # exponents preserve the order of squared distances without using cdist.
        ref = (h.double()[:, None] - weight.double()).square().sum(-1).argmin(-1)
        predictions.append(torch.stack([legacy, direct, ref], dim=1))
    cut = int(len(order) * task.train_fraction)
    rows = torch.cat(predictions)
    result = dict(id=cfg.run_id, step=meta["step"], sha256=sha256(path.read_bytes()).hexdigest())
    for split, index in (("train", slice(None, cut)), ("test", slice(cut, None))):
        old, new, ref = rows[index].unbind(1)
        y = answers[index]
        result[split] = dict(
            n=len(y), archived_correct=round(raw["stability"][f"final_{split}_acc"] * len(y)),
            historical_formula_cpu_correct=int((old == y).sum()),
            direct_correct=int((new == y).sum()), reference_correct=int((ref == y).sum()),
            historical_formula_cpu_vs_reference=int((old != ref).sum()),
            direct_vs_reference=int((new != ref).sum()),
        )
    return result


def main() -> None:
    """Write a separate, non-overwriting record of this targeted CPU check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "harmonic.json")
    target = parser.parse_args().output
    if torch.version.cuda is not None or torch.version.hip is not None:
        raise RuntimeError("CPU-only PyTorch required")
    if target.exists():
        raise FileExistsError(f"Choose a fresh --output path instead of {target}")
    paths = sorted((ROOT / "results/stage3").glob("S3-02_track1b_cmuon_harmonic_n[12]_s101.json"))
    if len(paths) != 2:
        raise FileNotFoundError("Expected both archived Harmonic controls")
    report = dict(utc=datetime.now(timezone.utc).isoformat(), torch=str(torch.__version__),
                  threads=torch.get_num_threads(), controls=[compare(path) for path in paths])
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
