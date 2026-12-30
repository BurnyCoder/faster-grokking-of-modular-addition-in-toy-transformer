"""Real-time FastAPI + SSE training, inference, and hardware telemetry dashboard server.

Global context:
    Provides a live web UI during training and interactive model inference displaying:
      - Real-time train/test accuracy and log-loss curves
      - Live W_E Fourier spectrum & geometry diagnostics (RMS norm, cos(G, W))
      - Real-time prompts and model top-3 predictions vs. ground truth
      - Weight-loading progress logs during interactive checkpoint inference
      - GPU VRAM, CPU, and system RAM telemetry
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from fastgrok.config import ExperimentConfig, configure_determinism_and_precision
from fastgrok.data import build_dataset
from fastgrok.models import build_model
from fastgrok.trainer import sample_predictions

UI_HTML_PATH = Path(__file__).resolve().parents[2] / "ui" / "live_dashboard.html"


def create_app() -> FastAPI:
    """Create FastAPI app holding live event history and SSE subscribers."""
    app = FastAPI(title="FastGrok Real-Time Training & Inference Dashboard")
    state: dict[str, Any] = {
        "events": [],
        "queues": [],
        "loaded_ckpt": None,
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
            await q.put(payload)
        return JSONResponse({"ok": True})

    @app.get("/api/stream")
    async def stream() -> StreamingResponse:
        q: asyncio.Queue = asyncio.Queue()
        state["queues"].append(q)

        async def _gen():
            try:
                # Replay recent history upon connect.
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
    async def run_inference(request: Request) -> JSONResponse:
        """Load a saved checkpoint with step-by-step weight-loading logs and predict (a, b)."""
        body = await request.json()
        ckpt_path = Path(body["checkpoint_path"])
        a_val = int(body.get("a", 17))
        b_val = int(body.get("b", 42))
        logs: list[str] = []

        def _log(msg: str) -> None:
            line = f"[{time.strftime('%H:%M:%S')}] {msg}"
            logs.append(line)
            state["inference_logs"].append(line)

        if not ckpt_path.exists():
            _log(f"ERROR: checkpoint not found: {ckpt_path}")
            return JSONResponse({"ok": False, "logs": logs}, status_code=404)

        _log(f"Reading checkpoint metadata from {ckpt_path.name}...")
        device = configure_determinism_and_precision(0)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ExperimentConfig.from_dict(ckpt["config"])
        _log(f"Building dataset ({cfg.task.name}, p={cfg.task.modulus}) on {device}...")
        dataset = build_dataset(cfg.task, device=device)
        _log(f"Instantiating {cfg.model.name} ({cfg.model.num_layers}L, d={cfg.model.d_model})...")
        model = build_model(cfg.model, dataset.vocab_size, dataset.num_classes, dataset.seq_len, device)
        _log(f"Loading {len(ckpt['model'])} state_dict tensors onto {device}...")
        model.load_state_dict(ckpt["model"])
        model.eval()
        _log("Weights loaded successfully. Running forward pass...")

        p = dataset.modulus
        a_mod, b_mod = a_val % p, b_val % p
        if dataset.seq_len == 3:
            inp = torch.tensor([[a_mod, b_mod, p]], dtype=torch.long, device=device)
        else:
            inp = torch.tensor([[a_mod, p + 1, b_mod, p]], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(inp)
            probs = torch.softmax(logits[0].to(torch.float64), dim=-1)
            top_p, top_i = torch.topk(probs, k=5)
        gt = (a_mod + b_mod) % p
        pred = int(top_i[0].item())
        _log(f"Result: ({a_mod} + {b_mod}) mod {p} = {gt} | Predicted = {pred} (p={float(top_p[0]):.6f})")
        return JSONResponse(
            {
                "ok": True,
                "ground_truth": gt,
                "prediction": pred,
                "correct": pred == gt,
                "top5": [{"class": int(top_i[k]), "prob": float(top_p[k])} for k in range(5)],
                "batch_samples": sample_predictions(model, dataset, num_samples=6),
                "logs": logs,
            }
        )

    return app


app = create_app()
