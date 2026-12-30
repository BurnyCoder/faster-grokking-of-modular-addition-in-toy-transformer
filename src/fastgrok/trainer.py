"""GPU-resident training engine with CUDA timing, CUDAGraph/compile modes, and live logging.

Global context:
    Implements the high-throughput training loop designed to push wall-clock time to
    sustained grokking toward sub-second / low-second latency on RTX 5070 while
    separating algorithmic speed from systems overhead (H3a vs H3b):
      - `gpu_resident`: full dataset permanently resident on CUDA, zero per-step `.item()`
        syncs inside training steps, strict CUDA-event timing excluding eval overhead.
      - `eager_reference`: faithfully reproduces upstream per-batch CPU->GPU `.to(device)`
        + per-step `.item()` sync overhead for H3b systems ablations.
      - `compile`: wraps forward+loss via `torch.compile` (with clean logged fallback if
        Triton is absent on Windows).
      - `cudagraph`: captures full-batch forward+backward+step inside `torch.cuda.CUDAGraph`
        (Manir & Rupa, 2026, arXiv:2603.25009 App. A.1) when optimizer supports static replay.
    Writes untruncated timestamped logs to `logs/` and streams real-time metrics + live
    sample predictions to the local training dashboard if enabled.
"""

from __future__ import annotations

import json
import logging
import math
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import psutil
import torch
import torch.nn as nn

from fastgrok.config import ExperimentConfig
from fastgrok.data import DatasetBundle
from fastgrok.losses import compute_loss, float64_cross_entropy
from fastgrok.metrics import (
    compute_ce_zero_sum_error,
    compute_fourier_diagnostics,
    compute_geometry_diagnostics,
    compute_stability_metrics,
    estimate_step_flops,
    fit_float64_linear_probe,
)
from fastgrok.optimizers import CompositeOptimizer


def _setup_file_logger(run_id: str, log_dir: Path) -> tuple[logging.Logger, Path]:
    """Create a timestamped untruncated file + console logger under `logs/`."""
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{run_id}_{ts}.log"
    logger = logging.getLogger(f"fastgrok.{run_id}.{ts}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.propagate = False
    return logger, log_path


def _post_telemetry(url: Optional[str], payload: dict[str, Any]) -> None:
    """Non-blocking best-effort POST of live step metrics & sample prompts to dashboard."""
    if not url:
        return
    try:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{url.rstrip('/')}/api/event",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=0.5):
            pass
    except Exception:
        pass


def _hardware_snapshot(device: torch.device) -> dict[str, float]:
    """Read current GPU VRAM allocated/peak, CPU%, and system RAM usage."""
    proc = psutil.Process()
    ram_gb = proc.memory_info().rss / (1024.0**3)
    sys_ram = psutil.virtual_memory()
    snap = {
        "cpu_percent": float(psutil.cpu_percent(interval=None)),
        "proc_ram_gb": float(ram_gb),
        "sys_ram_used_gb": float(sys_ram.used / (1024.0**3)),
        "sys_ram_total_gb": float(sys_ram.total / (1024.0**3)),
        "gpu_vram_alloc_mb": 0.0,
        "gpu_vram_peak_mb": 0.0,
    }
    if device.type == "cuda":
        snap["gpu_vram_alloc_mb"] = float(torch.cuda.memory_allocated(device) / (1024.0**2))
        snap["gpu_vram_peak_mb"] = float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
    return snap


@torch.no_grad()
def sample_predictions(
    model: nn.Module,
    dataset: DatasetBundle,
    num_samples: int = 8,
) -> list[dict[str, Any]]:
    """Collect concrete held-out test prompts, top-3 predictions, probabilities, and ground truth."""
    was_train = model.training
    model.eval()
    n = min(num_samples, len(dataset.test_inputs))
    x = dataset.test_inputs[:n]
    y = dataset.test_targets[:n]
    logits = model(x)
    probs = torch.softmax(logits.to(torch.float64), dim=-1)
    top_p, top_idx = torch.topk(probs, k=min(3, probs.shape[-1]), dim=-1)

    rows: list[dict[str, Any]] = []
    for i in range(n):
        gt = int(y[i].item())
        pred = int(top_idx[i, 0].item())
        rows.append(
            {
                "prompt": dataset.format_example(x[i], gt),
                "formatted": dataset.format_example(x[i], gt, pred=pred),
                "ground_truth": gt,
                "prediction": pred,
                "correct": pred == gt,
                "top3": [
                    {"class": int(top_idx[i, k].item()), "prob": float(top_p[i, k].item())}
                    for k in range(top_idx.shape[-1])
                ],
            }
        )
    if was_train:
        model.train()
    return rows


def _should_eval(step: int, cfg: ExperimentConfig) -> bool:
    """Locked evaluation cadence: every 10 steps for t <= 2000, every 50 steps thereafter."""
    if step == 0 or step == cfg.train.total_budget:
        return True
    if step <= cfg.train.eval_early_until:
        return (step % cfg.train.eval_every_early) == 0
    return (step % cfg.train.eval_every_late) == 0


def _get_readout_weight(model: nn.Module) -> torch.Tensor:
    if hasattr(model, "unembed"):
        return model.unembed.weight  # type: ignore[return-value]
    return model.head.weight  # type: ignore[return-value]


def run_training_loop(
    cfg: ExperimentConfig,
    model: nn.Module,
    dataset: DatasetBundle,
    comp_opt: CompositeOptimizer,
    device: torch.device,
) -> dict[str, Any]:
    """Execute complete training, stability-aware evaluation, and mechanistic diagnostics.

    Local explanation:
        Runs `total_budget = search_budget + stability_horizon` optimizer steps while
        measuring pure training-step GPU wall-clock separately from evaluation/diagnostics,
        firing the every-step post-memorization train-accuracy drop trigger, running
        periodic orbit-safe Fourier & geometry diagnostics, and fitting a float64 linear
        probe automatically if any post-grokking collapse occurs.
    """
    logger, log_path = _setup_file_logger(cfg.run_id, Path(cfg.train.log_dir))
    logger.info("Starting run_id=%s method=%s track=%s seed=%d", cfg.run_id, cfg.method_label, cfg.track, cfg.train.seed)
    logger.info("Config: %s", cfg.to_json())

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    n_train = len(dataset.train_inputs)
    batch_size = cfg.task.batch_size if cfg.task.batch_size is not None else n_train
    is_full_batch = batch_size >= n_train
    steps_per_epoch = 1.0 if is_full_batch else float(math.ceil(n_train / batch_size))
    need_aux = cfg.loss.name in ("harmonic", "r2g")
    readout_w = _get_readout_weight(model)

    # Optionally set up eager-reference CPU copies (for H3b systems baseline ONLY).
    cpu_train_x = dataset.train_inputs.detach().cpu() if cfg.train.execution_mode == "eager_reference" else None
    cpu_train_y = dataset.train_targets.detach().cpu() if cfg.train.execution_mode == "eager_reference" else None

    # Optional torch.compile (gracefully logs fallback if Triton backend is unavailable on Windows).
    forward_fn: nn.Module | Any = model
    compile_warmup_s = 0.0
    effective_mode = cfg.train.execution_mode
    if cfg.train.execution_mode == "compile":
        t_c0 = time.perf_counter()
        try:
            forward_fn = torch.compile(model, backend="aot_eager")
            _ = forward_fn(dataset.train_inputs[: min(32, n_train)])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            compile_warmup_s = time.perf_counter() - t_c0
            logger.info("torch.compile(backend='aot_eager') ready in %.3fs", compile_warmup_s)
        except Exception as exc:
            logger.warning("torch.compile unavailable (%s); falling back to gpu_resident", exc)
            forward_fn = model
            effective_mode = "gpu_resident"

    # Optional CUDAGraph capture for static full-batch loops without dynamic Python hooks.
    cuda_graph: Optional[torch.cuda.CUDAGraph] = None
    graph_loss_buf: Optional[torch.Tensor] = None
    graph_acc_buf: Optional[torch.Tensor] = None
    can_graph = (
        cfg.train.execution_mode == "cudagraph"
        and device.type == "cuda"
        and is_full_batch
        and comp_opt.go_muon is None
        and cfg.optimizer.name in ("adamw", "lion", "muon", "lean5", "normuon")
        and not cfg.optimizer.use_grokfast_ema
        and not cfg.optimizer.use_orthograd_interface
        and cfg.optimizer.warmup_steps == 0
    )
    if cfg.train.execution_mode == "cudagraph" and not can_graph:
        logger.info("CUDAGraph disabled for dynamic optimizer/minibatch config; using gpu_resident")
        effective_mode = "gpu_resident"

    # Optional resume from checkpoint for long runs.
    start_step = 0
    eval_history: list[dict[str, Any]] = []
    mech_history: list[dict[str, Any]] = []
    train_wall_s = 0.0
    if cfg.train.resume_from and Path(cfg.train.resume_from).exists():
        ckpt = torch.load(cfg.train.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        comp_opt.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        eval_history = list(ckpt.get("eval_history", []))
        mech_history = list(ckpt.get("mech_history", []))
        train_wall_s = float(ckpt.get("train_wall_s", 0.0))
        logger.info("Resumed from %s at step %d", cfg.train.resume_from, start_step)

    @torch.no_grad()
    def _evaluate(step: int, wall_s: float, trigger_reason: str = "cadence") -> dict[str, Any]:
        model.eval()
        # Full train and test evaluation in chunks (never touches gradients).
        tr_corr, tr_loss_sum = 0, 0.0
        for i in range(0, n_train, 2048):
            xb = dataset.train_inputs[i : i + 2048]
            yb = dataset.train_targets[i : i + 2048]
            lg = model(xb)
            tr_corr += int((lg.argmax(dim=-1) == yb).sum().item())
            tr_loss_sum += float(float64_cross_entropy(lg, yb).item()) * len(yb)
        te_corr, te_loss_sum = 0, 0.0
        n_test = len(dataset.test_inputs)
        for i in range(0, n_test, 2048):
            xb = dataset.test_inputs[i : i + 2048]
            yb = dataset.test_targets[i : i + 2048]
            lg = model(xb)
            te_corr += int((lg.argmax(dim=-1) == yb).sum().item())
            te_loss_sum += float(float64_cross_entropy(lg, yb).item()) * len(yb)
        model.train()
        rec = {
            "step": step,
            "epoch": float(step) / steps_per_epoch,
            "train_wall_s": float(wall_s),
            "train_acc": float(tr_corr) / float(n_train),
            "test_acc": float(te_corr) / float(n_test),
            "train_loss_fp64": float(tr_loss_sum) / float(n_train),
            "test_loss_fp64": float(te_loss_sum) / float(n_test),
            "trigger": trigger_reason,
        }
        eval_history.append(rec)
        return rec

    # Initial step-0 evaluation & sample predictions.
    if start_step == 0:
        r0 = _evaluate(0, 0.0, trigger_reason="init")
        logger.info("step=0 | train_acc=%.4f test_acc=%.4f train_loss=%.4f test_loss=%.4f", r0["train_acc"], r0["test_acc"], r0["train_loss_fp64"], r0["test_loss_fp64"])
        _post_telemetry(
            cfg.train.live_dashboard_url,
            {
                "type": "eval",
                "run_id": cfg.run_id,
                "method": cfg.method_label,
                "metrics": r0,
                "samples": sample_predictions(model, dataset, num_samples=6),
                "hardware": _hardware_snapshot(device),
            },
        )

    # Minibatch permutation generator seeded deterministically from train.seed.
    mb_gen = torch.Generator(device=device if effective_mode != "eager_reference" else "cpu")
    mb_gen.manual_seed(cfg.train.seed + 77_777)
    perm_idx = torch.randperm(n_train, generator=mb_gen, device=mb_gen.device)
    mb_cursor = 0

    def _next_batch() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal perm_idx, mb_cursor
        if is_full_batch:
            if effective_mode == "eager_reference":
                assert cpu_train_x is not None and cpu_train_y is not None
                return cpu_train_x.to(device), cpu_train_y.to(device)
            return dataset.train_inputs, dataset.train_targets
        if mb_cursor + batch_size > n_train and (cfg.task.drop_last or mb_cursor >= n_train):
            perm_idx = torch.randperm(n_train, generator=mb_gen, device=mb_gen.device)
            mb_cursor = 0
        end = min(mb_cursor + batch_size, n_train)
        idx = perm_idx[mb_cursor:end]
        mb_cursor = end
        if effective_mode == "eager_reference":
            assert cpu_train_x is not None and cpu_train_y is not None
            return cpu_train_x[idx].to(device), cpu_train_y[idx].to(device)
        return dataset.train_inputs[idx], dataset.train_targets[idx]

    # Capture CUDAGraph if enabled and eligible (warmup 3 uncaptured steps? Wait: capture
    # on a temporary clone so step 1 starts from exact W_0, or replay directly after 0-lr warmup!).
    if can_graph:
        t_g0 = time.perf_counter()
        try:
            # Save exact W_0 and optimizer state, run 3 warmup steps, restore W_0, then capture graph.
            w0_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            for _ in range(3):
                comp_opt.zero_grad()
                lg = model(dataset.train_inputs)
                loss = compute_loss(lg, dataset.train_targets, cfg.loss)
                loss.backward()
                comp_opt.step()
            model.load_state_dict(w0_backup)
            for opt in comp_opt.optimizers:
                for st in opt.state.values():
                    for k_s, v_s in st.items():
                        if isinstance(v_s, torch.Tensor):
                            v_s.zero_()
            torch.cuda.synchronize(device)
            cuda_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph):
                comp_opt.zero_grad()
                lg = model(dataset.train_inputs)
                graph_loss_buf = compute_loss(lg, dataset.train_targets, cfg.loss)
                graph_acc_buf = (lg.argmax(dim=-1) == dataset.train_targets).float().mean()
                graph_loss_buf.backward()
                comp_opt.step()
            # Graph capture executed 1 step during recording -> step 1 already ran; restore W_0!
            model.load_state_dict(w0_backup)
            for opt in comp_opt.optimizers:
                for st in opt.state.values():
                    for k_s, v_s in st.items():
                        if isinstance(v_s, torch.Tensor):
                            v_s.zero_()
            comp_opt.step_idx = 0
            torch.cuda.synchronize(device)
            compile_warmup_s = time.perf_counter() - t_g0
            logger.info("CUDAGraph captured cleanly in %.3fs", compile_warmup_s)
        except Exception as exc:
            logger.warning("CUDAGraph capture failed (%s); falling back to gpu_resident", exc)
            cuda_graph = None
            effective_mode = "gpu_resident"

    memorized = False
    collapse_probe_result: Optional[dict[str, float]] = None
    first_99_seen = False
    early_stop_after_verified: Optional[int] = None
    model.train()

    # Main training loop: timing strictly wraps step execution (excluding eval & diagnostics).
    for step in range(start_step + 1, cfg.train.total_budget + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        if cuda_graph is not None:
            cuda_graph.replay()
            step_train_acc_tensor = graph_acc_buf
        else:
            bx, by = _next_batch()
            comp_opt.zero_grad()
            comp_opt.prepare_step()
            if need_aux:
                logits, aux = forward_fn(bx, return_aux=True)
                loss = compute_loss(logits, by, cfg.loss, aux=aux, readout_weight=readout_w)
            else:
                logits = forward_fn(bx)
                loss = compute_loss(logits, by, cfg.loss)
            loss.backward()
            comp_opt.step()
            if effective_mode == "eager_reference":
                # Deliberately mirror upstream `.item()` host stalls in H3b eager baseline.
                _ = loss.item()
                _ = (logits.argmax(dim=-1) == by).float().mean().item()
            step_train_acc_tensor = (logits.detach().argmax(dim=-1) == by).float().mean() if is_full_batch else None

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_wall_s += time.perf_counter() - t0

        # Every-step train-acc drop trigger (Janati 2608.07436 §4.4) on full-batch post-memorization.
        drop_triggered = False
        if memorized and step_train_acc_tensor is not None:
            if float(step_train_acc_tensor.item()) < cfg.train.train_drop_trigger_acc:
                drop_triggered = True

        do_eval = _should_eval(step, cfg) or drop_triggered
        if do_eval:
            rec = _evaluate(step, train_wall_s, trigger_reason="train_drop" if drop_triggered else "cadence")
            if rec["train_acc"] >= 0.99:
                memorized = True
            if rec["test_acc"] >= 0.99 and not first_99_seen and step <= cfg.train.search_budget:
                first_99_seen = True
                early_stop_after_verified = step + cfg.train.stability_horizon

            # Fit training-only float64 linear probe on the first observed post-grok collapse.
            if first_99_seen and rec["test_acc"] < 0.95 and collapse_probe_result is None:
                collapse_probe_result = fit_float64_linear_probe(model, dataset)
                collapse_probe_result["collapse_step"] = float(step)
                collapse_probe_result["collapse_test_acc"] = float(rec["test_acc"])
                logger.warning(
                    "Post-grok collapse at step=%d (test_acc=%.4f) | float64 probe test_acc=%.4f",
                    step,
                    rec["test_acc"],
                    collapse_probe_result["probe_test_acc"],
                )

            if step <= 500 or step % 500 == 0 or drop_triggered or step == early_stop_after_verified:
                logger.info(
                    "step=%d (ep=%.1f) | wall=%.3fs | train_acc=%.4f test_acc=%.4f | tr_loss=%.3e te_loss=%.3e [%s]",
                    step,
                    rec["epoch"],
                    train_wall_s,
                    rec["train_acc"],
                    rec["test_acc"],
                    rec["train_loss_fp64"],
                    rec["test_loss_fp64"],
                    rec["trigger"],
                )
                _post_telemetry(
                    cfg.train.live_dashboard_url,
                    {
                        "type": "eval",
                        "run_id": cfg.run_id,
                        "method": cfg.method_label,
                        "metrics": rec,
                        "samples": sample_predictions(model, dataset, num_samples=6),
                        "hardware": _hardware_snapshot(device),
                    },
                )

        # Periodic orbit-safe Fourier & weight/gradient geometry diagnostics.
        if cfg.train.mech_eval_every > 0 and (step % cfg.train.mech_eval_every == 0 or step == early_stop_after_verified):
            geom = compute_geometry_diagnostics(model)
            fourier = compute_fourier_diagnostics(model, dataset)
            with torch.no_grad():
                tr_lg = model(dataset.train_inputs[: min(1024, n_train)])
            ce_err = compute_ce_zero_sum_error(tr_lg, dataset.train_targets[: min(1024, n_train)])
            mech_rec = {"step": step, **geom, **ce_err, **{k: v for k, v in fourier.items() if k != "embed_spectrum"}}
            mech_history.append(mech_rec)
            _post_telemetry(
                cfg.train.live_dashboard_url,
                {
                    "type": "mech",
                    "run_id": cfg.run_id,
                    "method": cfg.method_label,
                    "mech": mech_rec,
                    "embed_spectrum": fourier.get("embed_spectrum", []),
                },
            )

        # Stop once sustained 99% has been verified for the full mandatory stability_horizon
        # (AND we have passed at least search_budget or verified sustained crossing without collapse).
        if early_stop_after_verified is not None and step >= early_stop_after_verified:
            stab_now = compute_stability_metrics(eval_history, cfg.train.search_budget, cfg.train.stability_horizon)
            if stab_now["t_sustained_99"] is not None:
                logger.info(
                    "Verified sustained >=99%% crossing at step=%d through horizon=%d; stopping cleanly.",
                    stab_now["t_sustained_99"],
                    step,
                )
                break
            else:
                # Recompute horizon if earlier crossing relapsed and a later crossing succeeded.
                later_99 = next(
                    (
                        r["step"]
                        for r in reversed(eval_history)
                        if r["step"] <= cfg.train.search_budget and r["test_acc"] >= 0.99
                    ),
                    None,
                )
                if later_99 is not None and later_99 + cfg.train.stability_horizon > early_stop_after_verified:
                    early_stop_after_verified = later_99 + cfg.train.stability_horizon

    # Final mechanistic snapshot, concrete output samples, and stability summary.
    final_geom = compute_geometry_diagnostics(model)
    final_fourier = compute_fourier_diagnostics(model, dataset)
    final_samples = sample_predictions(model, dataset, num_samples=12)
    stability = compute_stability_metrics(eval_history, cfg.train.search_budget, cfg.train.stability_horizon)
    steps_executed = eval_history[-1]["step"] if eval_history else 0
    ms_per_step = (1000.0 * train_wall_s / max(steps_executed, 1))
    flops_per_step = estimate_step_flops(cfg.model, dataset.seq_len, dataset.num_classes, batch_size, cfg.optimizer)
    flops_to_grok = (
        flops_per_step * float(stability["t_sustained_99"])
        if stability["t_sustained_99"] is not None
        else None
    )

    comp_opt.cleanup()

    summary = {
        "run_id": cfg.run_id,
        "stage": cfg.stage,
        "track": cfg.track,
        "method_label": cfg.method_label,
        "config": cfg.to_dict(),
        "effective_execution_mode": effective_mode,
        "compile_warmup_s": float(compile_warmup_s),
        "steps_executed": int(steps_executed),
        "steps_per_epoch": float(steps_per_epoch),
        "total_train_wall_s": float(train_wall_s),
        "ms_per_step": float(ms_per_step),
        "flops_per_step": float(flops_per_step),
        "flops_to_sustained_99": flops_to_grok,
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "stability": stability,
        "final_geometry": final_geom,
        "final_fourier": final_fourier,
        "collapse_probe": collapse_probe_result,
        "sample_predictions": final_samples,
        "hardware": _hardware_snapshot(device),
        "log_path": str(log_path),
        "eval_history": eval_history,
        "mech_history": mech_history,
    }

    # Log concrete sample predictions vs. ground truth cleanly in log file.
    logger.info("=== FINAL SUMMARY run_id=%s ===", cfg.run_id)
    logger.info(
        "T_train99=%s | T_first95=%s | T_first99=%s | T_sust95=%s | T_sust99=%s | W_sust99=%s | ms/step=%.3f | collapses=%d",
        stability["t_train_99"],
        stability["t_first_95"],
        stability["t_first_99"],
        stability["t_sustained_95"],
        stability["t_sustained_99"],
        f"{stability['w_sustained_99']:.3f}s" if stability["w_sustained_99"] is not None else "DNF",
        ms_per_step,
        stability["collapse_count_after_99"],
    )
    for row in final_samples[:6]:
        logger.info("Sample: %s", row["formatted"])

    # Persist raw result JSON (single source of truth for regenerate_all.py).
    res_dir = Path(cfg.train.results_dir) / cfg.stage
    res_dir.mkdir(parents=True, exist_ok=True)
    res_path = res_dir / f"{cfg.run_id}.json"
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["result_path"] = str(res_path)

    # Optionally save checkpoint for Hugging Face Collection upload & inference UI.
    if cfg.train.save_checkpoint:
        ckpt_dir = Path(cfg.train.checkpoint_dir) / cfg.stage
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{cfg.run_id}.pt"
        torch.save(
            {
                "run_id": cfg.run_id,
                "config": cfg.to_dict(),
                "step": steps_executed,
                "model": model.state_dict(),
                "stability": stability,
                "sample_predictions": final_samples,
            },
            ckpt_path,
        )
        summary["checkpoint_path"] = str(ckpt_path)

    return summary
