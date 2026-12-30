"""Real-time FastAPI + SSE training, inference, and hardware telemetry dashboard server.

Global context:
    Hardened against Review #2 security & reliability findings:
      - Confines `/api/infer` checkpoint paths strictly inside a resolved `checkpoint_root`
        directory (blocks `..`, absolute paths outside root, and Windows UNC paths).
      - Loads weights exclusively via `torch.load(..., weights_only=True)` from pure-tensor
        `.pt` files paired with plain JSON `.meta.json` config metadata (zero Pickle RCE!).
      - Computes exact task-aware ground truth across mod-add, mod-sub, mod-div, and S5.
      - Uses sync `def` route for blocking inference (runs in Starlette threadpool, never
        stalls SSE event streams) and bounds per-client SSE queues (`maxsize=256`).
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Optional

import torch
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from fastgrok.config import ExperimentConfig, configure_determinism_and_precision
from fastgrok.data import build_dataset
from fastgrok.models import build_model
from fastgrok.trainer import sample_predictions

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UI_HTML_PATH = PROJECT_ROOT / "ui" / "live_dashboard.html"


def _resolve_safe_checkpoint(raw_path: str, checkpoint_root: Path) -> Path:
    """Resolve `raw_path` strictly under `checkpoint_root` with `.pt` suffix (Review #2 C10)."""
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

        a_val = int(body.get("a", 17))
        b_val = int(body.get("b", 42))

        _log(f"Reading JSON config metadata from {meta_path.name}...")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = ExperimentConfig.from_dict(meta["config"])
        device = configure_determinism_and_precision(0)
        _log(f"Building dataset ({cfg.task.name}, p={cfg.task.modulus}) on {device}...")
        dataset = build_dataset(cfg.task, device=device)
        _log(f"Instantiating {cfg.model.name} ({cfg.model.num_layers}L, d={cfg.model.d_model})...")
        model = build_model(cfg.model, dataset.vocab_size, dataset.num_classes, dataset.seq_len, device)
        _log(f"Safely loading weights (weights_only=True) from {ckpt_path.name}...")
        weights = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(weights)
        model.eval()
        _log(f"Weights loaded successfully ({len(weights)} tensors). Running forward pass...")

        p = dataset.modulus
        a_mod = a_val % p
        b_mod = (1 + (b_val % (p - 1))) if cfg.task.name == "mod_div_power" else (b_val % p)
        if dataset.seq_len == 3:
            inp = torch.tensor([[a_mod, b_mod, p]], dtype=torch.long, device=device)
        else:
            inp = torch.tensor([[a_mod, p + 1, b_mod, p]], dtype=torch.long, device=device)

        # Look up exact task-aware ground truth directly from dataset.all_inputs / all_targets.
        matches = (dataset.all_inputs == inp).all(dim=-1).nonzero(as_tuple=False)
        gt = int(dataset.all_targets[matches[0, 0]].item()) if len(matches) > 0 else -1

        with torch.no_grad():
            logits = model(inp)
            probs = torch.softmax(logits[0].to(torch.float64), dim=-1)
            top_p, top_i = torch.topk(probs, k=min(5, probs.shape[-1]))
        pred = int(top_i[0].item())
        _log(f"Result: {dataset.format_example(inp[0], gt, pred=pred)} (p={float(top_p[0]):.6f})")
        return JSONResponse(
            {
                "ok": True,
                "ground_truth": gt,
                "prediction": pred,
                "correct": pred == gt,
                "top5": [{"class": int(top_i[k]), "prob": float(top_p[k])} for k in range(top_i.shape[-1])],
                "batch_samples": sample_predictions(model, dataset, num_samples=6),
                "logs": logs,
            }
        )

    return app


app = create_app()
