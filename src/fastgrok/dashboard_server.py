"""Loopback FastAPI monitor for telemetry, archived replay and trusted local weights.

Use the same decision rule as the trainer. The held-out samples and the manually
entered query are reported separately because the latter can be in the train set.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Optional

import torch
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from fastgrok.config import ExperimentConfig, configure_determinism_and_precision
from fastgrok.data import build_dataset
from fastgrok.losses import prediction_probabilities, predict_logits
from fastgrok.metrics import require_finite
from fastgrok.models import build_model
from fastgrok.trainer import sample_predictions

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UI_HTML_PATH = PROJECT_ROOT / "ui" / "live_dashboard.html"


def _resolve_safe_checkpoint(raw_path: str, checkpoint_root: Path) -> Path:
    """Resolve a model path under the configured root, excluding optimizer files."""
    if not raw_path or raw_path.startswith("\\\\") or raw_path.startswith("//"):
        raise PermissionError("UNC and network paths are forbidden.")
    root = checkpoint_root.resolve()
    cand = Path(raw_path)
    resolved = (root / cand).resolve() if not cand.is_absolute() else cand.resolve()
    if not resolved.is_relative_to(root):
        raise PermissionError(f"Checkpoint path must stay inside {root}")
    if resolved.suffix != ".pt" or resolved.name.endswith(".opt.pt"):
        raise PermissionError("Only model weight `.pt` files are permitted.")
    return resolved


def create_app(checkpoint_root: Optional[Path] = None) -> FastAPI:
    """Create FastAPI app holding live event history and bounded SSE subscribers."""
    root_dir = (checkpoint_root or (PROJECT_ROOT / "checkpoints")).resolve()
    app = FastAPI(title="FastGrok Real-Time Training & Inference Dashboard")
    state: dict[str, Any] = {
        "events": [],
        "queues": [],
        "inference_logs": [],
    }

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return UI_HTML_PATH.read_text(encoding="utf-8")

    @app.get("/docs/archive.js")
    async def replay_data() -> FileResponse:
        """Serve the same archived evaluations as the public explorer for local replay."""
        return FileResponse(PROJECT_ROOT / "docs" / "archive.js", media_type="text/javascript")

    @app.get("/api/history")
    async def history() -> JSONResponse:
        return JSONResponse({"events": state["events"][-500:], "inference_logs": state["inference_logs"][-100:]})

    @app.post("/api/event")
    async def ingest_event(request: Request) -> JSONResponse:
        payload = await request.json()
        payload["server_ts"] = time.time()
        state["events"].append(payload)
        if len(state["events"]) > 2000:
            state["events"] = state["events"][-1000:]
        for q in list(state["queues"]):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass
        return JSONResponse({"ok": True})

    @app.get("/api/stream")
    async def stream() -> StreamingResponse:
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        state["queues"].append(q)

        async def _gen():
            try:
                for ev in state["events"][-200:]:
                    yield f"data: {json.dumps(ev)}\n\n"
                while True:
                    ev = await q.get()
                    yield f"data: {json.dumps(ev)}\n\n"
            finally:
                if q in state["queues"]:
                    state["queues"].remove(q)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.post("/api/infer")
    def run_inference(body: dict[str, Any]) -> JSONResponse:
        """Load pure-tensor checkpoint safely (`weights_only=True`) and predict (a, b)."""
        logs: list[str] = []

        def _log(msg: str) -> None:
            line = f"[{time.strftime('%H:%M:%S')}] {msg}"
            logs.append(line)
            state["inference_logs"].append(line)

        try:
            ckpt_path = _resolve_safe_checkpoint(str(body.get("checkpoint_path", "")), root_dir)
        except PermissionError as exc:
            _log(f"REJECTED: {exc}")
            return JSONResponse({"ok": False, "error": str(exc), "logs": logs}, status_code=403)

        meta_path = ckpt_path.with_suffix(".meta.json")
        if not ckpt_path.exists() or not meta_path.exists():
            _log(f"ERROR: checkpoint or metadata not found: {ckpt_path.name}")
            return JSONResponse({"ok": False, "logs": logs}, status_code=404)

        a_val, b_val = body.get("a", 17), body.get("b", 42)
        if type(a_val) is not int or type(b_val) is not int:
            return JSONResponse({"ok": False, "error": "Enter two integers."}, status_code=422)

        _log(f"Reading JSON config metadata from {meta_path.name}...")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = ExperimentConfig.from_dict(meta["config"])
        device = configure_determinism_and_precision(0)
        domain = "permutation indices" if cfg.task.name.startswith("s5") else f"p={cfg.task.modulus}"
        _log(f"Building dataset ({cfg.task.name}, {domain}) on {device}...")
        dataset = build_dataset(cfg.task, device=device)
        # A query must use the exact tokens entered. In particular 1 maps to 1 in
        # modular division, and 0 is an invalid denominator rather than an alias for 1.
        p = dataset.modulus
        minimum_b = int(cfg.task.name == "mod_div_power")
        if not (0 <= a_val < p and minimum_b <= b_val < p):
            _log(f"Use a in [0, {p - 1}] and b in [{minimum_b}, {p - 1}] for {cfg.task.name}.")
            return JSONResponse({"ok": False, "error": logs[-1], "logs": logs}, status_code=422)
        _log(f"Instantiating {cfg.model.name} ({cfg.model.num_layers}L, d={cfg.model.d_model})...")
        model = build_model(cfg.model, dataset.vocab_size, dataset.num_classes, dataset.seq_len, device)
        _log(f"Safely loading weights (weights_only=True) from {ckpt_path.name}...")
        weights = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(weights)
        model.eval()
        _log(f"Weights loaded successfully ({len(weights)} tensors). Running forward pass...")

        # Both prompt formats end with the second operand followed by '='.
        inputs = dataset.all_inputs
        index = ((inputs[:, 0] == a_val) & (inputs[:, -2] == b_val)).nonzero().item()
        inp = inputs[index : index + 1]
        gt = int(dataset.all_targets[index])
        split = "train" if bool(dataset.train_mask[index]) else "held out"

        try:
            with torch.no_grad():
                logits = predict_logits(model, inp, cfg.loss)[0]
                require_finite(logits, "query logits")
                probs = prediction_probabilities(logits, cfg.loss)
                require_finite(probs, "query probabilities")
                # Rank before probability rounding. Stable order breaks ties like argmax.
                # https://docs.pytorch.org/docs/stable/generated/torch.argsort.html
                top_i = logits.argsort(stable=True, descending=True)[:5]
                top_p = probs[top_i]
                examples = sample_predictions(model, dataset, num_samples=6, loss_cfg=cfg.loss)
        except FloatingPointError as exc:
            _log(f"ERROR: {exc}")
            return JSONResponse({"ok": False, "error": str(exc), "logs": logs}, status_code=422)
        pred = int(top_i[0].item())
        _log(f"Result ({split}): {dataset.format_example(inp[0], gt, pred=pred)} (p={float(probs[pred]):.6f})")
        return JSONResponse(
            {
                "ok": True,
                "ground_truth": gt,
                "split": split,
                "prediction": pred,
                "correct": pred == gt,
                "top5": [{"class": int(top_i[k]), "prob": float(top_p[k])} for k in range(top_i.shape[-1])],
                "batch_samples": examples,
                "logs": logs,
            }
        )

    return app


app = create_app()
