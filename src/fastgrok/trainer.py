"""Training, evaluation and logging for CPU or CUDA.

Timed updates exclude diagnostics and post-update training accuracy checks.
Earlier records used a different monitoring protocol and could stop early.
See reports/preregistration.md §4 and reports/reviews/monitoring-fidelity.md.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import psutil
import torch
import torch.nn as nn

from fastgrok.config import HAS_WINDOWS_CL, ExperimentConfig, LossConfig
from fastgrok.data import DatasetBundle
from fastgrok.losses import (
    compute_loss, float64_cross_entropy, get_readout_weight, prediction_probabilities, predict_logits,
    stablemax_cross_entropy,
)
from fastgrok.metrics import (
    compute_ce_zero_sum_error,
    compute_fourier_diagnostics,
    compute_geometry_diagnostics,
    compute_stability_metrics,
    estimate_step_flops,
    fit_float64_linear_probe,
    require_finite,
)
from fastgrok.optimizers import CompositeOptimizer


def _setup_file_logger(run_id: str, log_dir: Path) -> tuple[logging.Logger, Path]:
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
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


def _strict_json(payload: Any, label: str, *, indent: int | None = None) -> str:
    """Python otherwise emits NaN/Infinity. https://docs.python.org/3/library/json.html"""
    try:
        return json.dumps(payload, allow_nan=False, indent=indent)
    except ValueError as exc:
        if "Out of range float values" not in str(exc):
            raise
        raise FloatingPointError(f"Nonfinite value in {label}") from exc


def _post_telemetry(url: Optional[str], payload: dict[str, Any]) -> None:
    if not url:
        return
    body = _strict_json(payload, "dashboard telemetry").encode("utf-8")
    try:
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
    loss_cfg: Optional[LossConfig] = None,
) -> list[dict[str, Any]]:
    was_train = model.training
    model.eval()
    n = min(num_samples, len(dataset.test_inputs))
    x = dataset.test_inputs[:n]
    y = dataset.test_targets[:n]
    logits = predict_logits(model, x, loss_cfg=loss_cfg)
    require_finite(logits, "sample logits")
    probs = prediction_probabilities(logits, loss_cfg)
    require_finite(probs, "sample probabilities")
    # Stable sort breaks prediction ties in the same order as argmax during evaluation.
    top_idx = logits.argsort(dim=-1, descending=True, stable=True)[:, :3]
    top_p = probs.gather(-1, top_idx)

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


@torch.no_grad()
def _split_metrics(
    model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor, loss_cfg: LossConfig,
    split: str, chunk_size: int = 2048, no_rev_mask: Optional[torch.Tensor] = None,
) -> dict[str, float]:
    """Keep the original softmax comparison and also report StableMax log loss and reversal-free accuracy.

    The probability link changes predictive loss even though it preserves argmax.
    See https://arxiv.org/pdf/2501.04697#page=5, Eqs. 5–6 and Proposition 1.
    """
    correct = 0
    no_rev_correct = 0
    no_rev_total = 0
    ce_sum = stablemax_sum = 0.0
    for i in range(0, len(inputs), chunk_size):
        batch = slice(i, i + chunk_size)
        labels = targets[batch]
        scores = predict_logits(model, inputs[batch], loss_cfg=loss_cfg)
        require_finite(scores, f"{split} logits")
        hits = scores.argmax(dim=-1) == labels
        correct += int(hits.sum().item())
        if no_rev_mask is not None:
            nr = no_rev_mask[batch]
            n_nr = int(nr.sum().item())
            if n_nr > 0:
                no_rev_correct += int(hits[nr].sum().item())
                no_rev_total += n_nr
        # Weight chunk means by their sizes so a short last chunk has its proper share.
        ce_sum += float(float64_cross_entropy(scores, labels).item()) * len(labels)
        if loss_cfg.name == "stablemax":
            stablemax_sum += float(stablemax_cross_entropy(scores.double(), labels).item()) * len(labels)
    if not math.isfinite(ce_sum) or not math.isfinite(stablemax_sum):
        raise FloatingPointError(f"Nonfinite {split} loss during evaluation")
    metrics = {f"{split}_acc": correct / len(inputs), f"{split}_loss_fp64": ce_sum / len(inputs)}
    if no_rev_mask is not None and no_rev_total > 0:
        metrics[f"{split}_acc_no_rev"] = no_rev_correct / no_rev_total
    if loss_cfg.name == "stablemax":
        metrics[f"{split}_stablemax_nll_fp64"] = stablemax_sum / len(inputs)
    return metrics


@torch.no_grad()
def _training_accuracy(
    model: nn.Module, dataset: DatasetBundle, loss_cfg: LossConfig, chunk_size: int = 2048,
) -> float:
    """Observe the complete post-update training split, including short final batches."""
    was_training = model.training
    model.eval()
    try:
        correct = 0
        for i in range(0, len(dataset.train_inputs), chunk_size):
            batch = slice(i, i + chunk_size)
            scores = predict_logits(model, dataset.train_inputs[batch], loss_cfg)
            require_finite(scores, "training monitor logits")
            predicted = scores.argmax(-1)
            correct += int((predicted == dataset.train_targets[batch]).sum().item())
        return correct / len(dataset.train_inputs)
    finally:
        model.train(was_training)


def compute_next_verified_target(
    eval_history: list[dict[str, Any]],
    search_budget: int,
    stability_horizon: int,
) -> Optional[int]:
    """Schedule an extra evaluation at the end of the current qualifying streak.

    Local explanation:
        Walks backward from the latest eval: if latest `test_acc < 0.99`, returns `None`
        (no active unbroken >=99% streak). Otherwise finds the earliest step `s <= search_budget`
        starting the current unbroken `>= 0.99` suffix and returns `s + stability_horizon`.
    """
    if not eval_history or float(eval_history[-1]["test_acc"]) < 0.99:
        return None
    earliest_s: Optional[int] = None
    for rec in reversed(eval_history):
        if float(rec["test_acc"]) >= 0.99:
            s = int(rec["step"])
            if s <= search_budget:
                earliest_s = s
        else:
            break
    if earliest_s is None:
        return None
    return earliest_s + stability_horizon


def _should_eval(step: int, cfg: ExperimentConfig, target_step: Optional[int]) -> bool:
    if step == 0 or step == cfg.train.total_budget:
        return True
    if target_step is not None and step == target_step:
        return True
    if step <= cfg.train.eval_early_until:
        return (step % cfg.train.eval_every_early) == 0
    return (step % cfg.train.eval_every_late) == 0


def _atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text via sibling temporary file + fsync + atomic os.replace."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    """Save a PyTorch bundle via sibling temporary file + atomic os.replace."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _save_checkpoint_bundle(
    ckpt_base: Path,
    cfg: ExperimentConfig,
    model: nn.Module,
    comp_opt: CompositeOptimizer,
    step: int,
    train_wall_s: float,
    eval_history: list[dict[str, Any]],
    mech_history: list[dict[str, Any]],
    stability: dict[str, Any],
    final_samples: list[dict[str, Any]],
    stream_state: dict[str, Any],
    collapse_probe: Optional[dict[str, float]],
    *,
    extra_meta: Optional[dict[str, Any]] = None,
) -> Path:
    """Atomically save pure-tensor `.pt` (weights_only=True safe) + sibling `.opt.pt` and `.meta.json`."""
    ckpt_base.parent.mkdir(parents=True, exist_ok=True)
    # Write binary weights & optimizer first, then atomically commit `.meta.json` last so a
    # crash mid-write never leaves a torn metadata file pointing at partial tensors.
    _atomic_torch_save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_base)
    opt_path = ckpt_base.with_suffix(".opt.pt")
    _atomic_torch_save({**comp_opt.state_dict(), "stream_state": stream_state}, opt_path)
    meta_path = ckpt_base.with_suffix(".meta.json")
    meta_payload: dict[str, Any] = {
        "run_id": cfg.run_id,
        "config": cfg.to_dict(),
        "step": step,
        "train_wall_s": train_wall_s,
        "stability": stability,
        "sample_predictions": final_samples,
        "eval_history": eval_history,
        "mech_history": mech_history,
        "collapse_probe": collapse_probe,
    }
    if extra_meta:
        meta_payload.update(extra_meta)
    _atomic_write_text(meta_path, _strict_json(meta_payload, "checkpoint metadata", indent=2))
    return ckpt_base


def _remove_resume_bundle(resume_base: Path) -> None:
    """Remove transient periodic crash-recovery snapshots after clean final export."""
    for p in (
        resume_base,
        resume_base.with_suffix(".opt.pt"),
        resume_base.with_suffix(".meta.json"),
    ):
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass


@dataclass
class _Attempt:
    """Retain the current step and only fully validated evaluations if the run fails."""
    step: int = 0
    evaluations: list[dict[str, Any]] = field(default_factory=list)


def run_training_loop(
    cfg: ExperimentConfig,
    model: nn.Module,
    dataset: DatasetBundle,
    comp_opt: CompositeOptimizer,
    device: torch.device,
    *,
    provenance: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Return a completed summary or an explicitly separate numerical failure."""
    logger, log_path = _setup_file_logger(cfg.run_id, Path(cfg.train.log_dir))
    attempt = _Attempt()
    try:
        return _train_and_export(cfg, model, dataset, comp_opt, device, logger, log_path, attempt, provenance=provenance)
    except (FloatingPointError, torch.linalg.LinAlgError) as exc:
        # A failed retry must never replace a valid earlier result or checkpoint.
        path = Path(cfg.train.results_dir) / "failed_attempts" / cfg.stage / f"{log_path.stem}.json"
        logger.error("numerical_failure step=%d reason=%s record=%s", attempt.step, exc, path)
        failure = {
            "status": "numerical_failure", "run_id": cfg.run_id, "stage": cfg.stage,
            "failed_step": attempt.step, "reason": str(exc), "config": cfg.to_dict(),
            "effective_device": device.type, "log_path": str(log_path),
            "failure_path": str(path), "eval_history": attempt.evaluations,
            "provenance": provenance or {},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = _strict_json(failure, "failure record", indent=2)
        with path.open("x", encoding="utf-8") as file:
            file.write(encoded)
        _post_telemetry(cfg.train.live_dashboard_url, {
            "type": "numerical_failure", "run_id": cfg.run_id,
            "step": attempt.step, "reason": str(exc),
        })
        return failure
    finally:
        comp_opt.cleanup()
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()


def _train_and_export(
    cfg: ExperimentConfig,
    model: nn.Module,
    dataset: DatasetBundle,
    comp_opt: CompositeOptimizer,
    device: torch.device,
    logger: logging.Logger,
    log_path: Path,
    attempt: _Attempt,
    *,
    provenance: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run the numerical work without packaging a failed attempt as a completion."""
    run_wall_t0 = time.perf_counter()
    logger.info("Starting run_id=%s method=%s track=%s seed=%d", cfg.run_id, cfg.method_label, cfg.track, cfg.train.seed)
    logger.info("Config: %s", cfg.to_json())

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    n_train = len(dataset.train_inputs)
    batch_size = cfg.task.batch_size if cfg.task.batch_size is not None else n_train
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    batch_size = min(n_train, batch_size)
    is_full_batch = batch_size == n_train
    steps_per_epoch = n_train // batch_size if cfg.task.drop_last else math.ceil(n_train / batch_size)
    remainder = 0 if cfg.task.drop_last else n_train % batch_size

    def short_batches(step: int) -> int:
        """One short final batch per completed permutation when drop_last is false."""
        return step // steps_per_epoch if remainder else 0

    def examples_seen(step: int) -> int:
        """Count actual training examples, including any partially completed epoch."""
        return step * batch_size - short_batches(step) * (batch_size - remainder)

    need_aux = cfg.loss.name in ("harmonic", "r2g")
    readout_w = get_readout_weight(model)

    cpu_train_x = dataset.train_inputs.detach().cpu() if cfg.train.execution_mode == "eager_reference" else None
    cpu_train_y = dataset.train_targets.detach().cpu() if cfg.train.execution_mode == "eager_reference" else None

    forward_fn: nn.Module | Any = model
    compile_warmup_s = 0.0
    effective_mode = cfg.train.execution_mode
    if cfg.train.execution_mode == "compile":
        # Review #2 C6: honestly fall back when Dynamo/Inductor is disabled on Windows without cl/Triton.
        if not HAS_WINDOWS_CL or torch._dynamo.config.disable:
            logger.warning("torch.compile Inductor unavailable on Windows without MSVC/Triton; falling back to gpu_resident")
            effective_mode = "gpu_resident"
        else:
            t_c0 = time.perf_counter()
            try:
                forward_fn = torch.compile(model)
                _ = forward_fn(dataset.train_inputs[: min(32, n_train)])
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                compile_warmup_s = time.perf_counter() - t_c0
                logger.info("torch.compile ready in %.3fs", compile_warmup_s)
            except Exception as exc:
                logger.warning("torch.compile failed (%s); falling back to gpu_resident", exc)
                forward_fn = model
                effective_mode = "gpu_resident"

    # CUDAGraph eligibility (Review #2 C6: side-stream warmup + capturable=True + rollback safety).
    cuda_graph: Optional[torch.cuda.CUDAGraph] = None
    can_graph = (
        cfg.train.execution_mode == "cudagraph"
        and device.type == "cuda"
        and is_full_batch
        and not need_aux
        and comp_opt.go_muon is None
        and cfg.optimizer.name in ("adamw", "lion", "muon", "lean5", "normuon")
        and not cfg.optimizer.use_grokfast_ema
        and not cfg.optimizer.use_orthograd_interface
        and cfg.optimizer.warmup_steps == 0
        and not cfg.train.resume_from  # graph warmup would reset restored optimizer state
    )
    if cfg.train.execution_mode == "cudagraph" and not can_graph:
        logger.info("CUDAGraph ineligible for dynamic optimizer/minibatch/warmup config; using gpu_resident")
        effective_mode = "gpu_resident"

    # Resume cleanly from saved pure-tensor weights + optimizer + JSON metadata (Review #2 C10).
    start_step = 0
    eval_history = attempt.evaluations
    mech_history: list[dict[str, Any]] = []
    train_wall_s = 0.0
    eval_wall_s = 0.0
    mech_wall_s = 0.0
    base_e2e_wall_s = 0.0
    stream_state = None
    collapse_probe_result: Optional[dict[str, float]] = None
    milestones_saved: set[str] = set()
    milestone_paths: dict[str, str] = {}
    provenance_out: dict[str, Any] = dict(provenance or {})
    if cfg.train.resume_from:
        ckpt_p = Path(cfg.train.resume_from)
        meta_p = ckpt_p.with_suffix(".meta.json")
        opt_p = ckpt_p.with_suffix(".opt.pt")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        attempt.step = int(meta["step"])
        _strict_json(meta, "resume metadata")
        prior = ExperimentConfig.from_dict(meta["config"])
        if (prior.model, prior.task, prior.loss, prior.optimizer, prior.train.seed) != (
            cfg.model, cfg.task, cfg.loss, cfg.optimizer, cfg.train.seed
        ):
            raise ValueError("Resume requires matching model, task, loss, optimizer and seed")
        model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
        saved = torch.load(opt_p, map_location="cpu", weights_only=True)
        stream_state = saved.pop("stream_state", None)
        if stream_state is None:
            raise ValueError("Legacy checkpoint lacks the random stream required for exact continuation")
        if stream_state["device"] != device.type or stream_state["mode"] != effective_mode:
            raise ValueError("Cannot splice measurements across devices or execution modes")
        comp_opt.load_state_dict(saved)
        start_step = int(meta["step"])
        if comp_opt.step_idx != start_step or start_step >= cfg.train.total_budget:
            raise ValueError("Inconsistent checkpoint step or continuation budget")
        # A longer budget may inherit extra observations, never fictitious ones.
        # Enforce the requested cadence over the entire prefix and preserve the
        # original trigger rule. See reports/preregistration.md §4.
        history = meta["eval_history"]
        compute_stability_metrics(history, prior.train.search_budget, prior.train.stability_horizon)
        if not history or history[-1]["step"] != start_step or history[-1]["train_wall_s"] != meta["train_wall_s"]:
            raise ValueError("Checkpoint history disagrees with saved step or timer")
        observed = {row["step"] for row in history}
        if prior.train.train_drop_trigger_acc != cfg.train.train_drop_trigger_acc or any(
            _should_eval(s, cfg, None) and s not in observed for s in range(start_step + 1)
        ):
            raise ValueError("Resume requires compatible evaluation cadence and training-drop threshold")
        eval_history.extend(meta["eval_history"])
        mech_history = list(meta["mech_history"])
        train_wall_s = float(meta["train_wall_s"])
        eval_wall_s = float(meta.get("eval_wall_s", 0.0))
        mech_wall_s = float(meta.get("mech_wall_s", 0.0))
        base_e2e_wall_s = float(meta.get("end_to_end_wall_s", 0.0))
        collapse_probe_result = meta.get("collapse_probe")
        milestones_saved = set(meta.get("milestones_saved", []))
        milestone_paths = dict(meta.get("milestone_paths", {}))
        if meta.get("init_weight_sha256"):
            provenance_out["init_weight_sha256"] = meta["init_weight_sha256"]
        if meta.get("split_indices_sha256"):
            provenance_out["split_indices_sha256"] = meta["split_indices_sha256"]
        logger.info("Resumed cleanly from %s at step %d", ckpt_p, start_step)

    def _current_e2e_wall_s() -> float:
        return base_e2e_wall_s + (time.perf_counter() - run_wall_t0)

    @torch.no_grad()
    def _evaluate(step: int, wall_s: float, trigger_reason: str = "cadence") -> dict[str, Any]:
        nonlocal eval_wall_s
        t_ev0 = time.perf_counter()
        model.eval()
        train = _split_metrics(model, dataset.train_inputs, dataset.train_targets, cfg.loss, "train")
        test = _split_metrics(
            model,
            dataset.test_inputs,
            dataset.test_targets,
            cfg.loss,
            "test",
            no_rev_mask=dataset.test_no_rev_mask,
        )
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        eval_wall_s += time.perf_counter() - t_ev0
        rec = {
            "step": step,
            "epoch": examples_seen(step) / n_train,
            "examples_seen": examples_seen(step),
            "train_wall_s": float(wall_s),
            "end_to_end_wall_s": float(_current_e2e_wall_s()),
            **train, **test,
            "trigger": trigger_reason,
        }
        _strict_json(rec, "evaluation")
        eval_history.append(rec)
        return rec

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
                "samples": sample_predictions(model, dataset, num_samples=6, loss_cfg=cfg.loss),
                "hardware": _hardware_snapshot(device),
            },
        )

    mb_gen = torch.Generator(device=device if effective_mode != "eager_reference" else "cpu")
    mb_gen.manual_seed(cfg.train.seed + 77_777)
    perm_idx = torch.randperm(n_train, generator=mb_gen, device=mb_gen.device)
    mb_cursor = 0
    if stream_state is not None:
        # The seed alone cannot reproduce a shuffled partial epoch or stochastic
        # regularizer. https://docs.pytorch.org/docs/stable/generated/torch.Generator.html
        mb_gen.set_state(stream_state["generator"])
        perm_idx = stream_state["permutation"].to(mb_gen.device)
        mb_cursor = int(stream_state["cursor"])
        torch.set_rng_state(stream_state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(stream_state["cuda_rng"], device)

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

    # Side-stream warmup + rollback-safe CUDAGraph capture (Review #2 C6).
    if can_graph:
        t_g0 = time.perf_counter()
        w0_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        try:
            side = torch.cuda.Stream(device=device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                for _ in range(3):
                    comp_opt.zero_grad()
                    w_lg = model(dataset.train_inputs)
                    w_loss = compute_loss(w_lg, dataset.train_targets, cfg.loss)
                    w_loss.backward()
                    comp_opt.step()
                    del w_lg, w_loss
                comp_opt.zero_grad()
            torch.cuda.current_stream(device).wait_stream(side)
            # Reset weights & optimizer states cleanly (preserve allocated tensor addresses for graph!).
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    v.copy_(w0_backup[k])
                for opt in comp_opt.optimizers:
                    for st in opt.state.values():
                        for v_s in st.values():
                            if isinstance(v_s, torch.Tensor):
                                v_s.zero_()
                comp_opt.step_idx = 0
            torch.cuda.synchronize(device)

            cuda_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph):
                comp_opt.zero_grad()
                lg = model(dataset.train_inputs)
                loss = compute_loss(lg, dataset.train_targets, cfg.loss)
                loss.backward()
                comp_opt.step()

            # Restore exact W_0 & zeroed optimizer buffers so step 1 starts identically to gpu_resident!
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    v.copy_(w0_backup[k])
                for opt in comp_opt.optimizers:
                    for st in opt.state.values():
                        for v_s in st.values():
                            if isinstance(v_s, torch.Tensor):
                                v_s.zero_()
                comp_opt.step_idx = 0
            torch.cuda.synchronize(device)
            compile_warmup_s = time.perf_counter() - t_g0
            logger.info("CUDAGraph captured cleanly in %.3fs", compile_warmup_s)
        except Exception as exc:
            logger.warning("CUDAGraph capture failed (%s); rolling back to gpu_resident", exc)
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    v.copy_(w0_backup[k])
                for opt in comp_opt.optimizers:
                    opt.state.clear()
                comp_opt.step_idx = 0
            cuda_graph = None
            effective_mode = "gpu_resident"

    if stream_state is None:
        train_correct = [round(eval_history[0]["train_acc"] * n_train)]
    else:
        train_correct = stream_state.get("train_correct_by_step")
        if train_correct is None or len(train_correct) != start_step + 1:
            raise ValueError("Resume needs the complete per-update training monitor")
        if any(not 0 <= c <= n_train for c in train_correct) or any(
            train_correct[r["step"]] != round(r["train_acc"] * n_train) for r in eval_history
        ):
            raise ValueError("Training monitor disagrees with saved evaluation history")
    first_train = next((i for i, count in enumerate(train_correct) if 100 * count >= 99 * n_train), None)
    first_99_seen = any(r["test_acc"] >= 0.99 and r["step"] <= cfg.train.search_budget for r in eval_history)
    verification_step = compute_next_verified_target(eval_history, cfg.train.search_budget, cfg.train.stability_horizon)
    actual_steps_executed = start_step
    last_snapshot_t = time.perf_counter()
    resume_bundle_path = Path(cfg.train.checkpoint_dir) / cfg.stage / f"{cfg.run_id}.resume.pt"

    def _save_milestone(tag: str, cur_step: int) -> None:
        if not cfg.train.save_milestone_checkpoints or tag in milestones_saved:
            return
        m_path = Path(cfg.train.checkpoint_dir) / cfg.stage / f"{cfg.run_id}.milestone_{tag}.pt"
        m_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_torch_save({k: v.detach().cpu() for k, v in model.state_dict().items()}, m_path)
        milestones_saved.add(tag)
        milestone_paths[tag] = str(m_path)
        logger.info("Saved milestone checkpoint %s at step=%d -> %s", tag, cur_step, m_path)

    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    chunk_t0 = time.perf_counter()

    for step in range(start_step + 1, cfg.train.total_budget + 1):
        attempt.step = step
        actual_steps_executed = step
        is_mech_step = cfg.train.mech_eval_every > 0 and (
            (step % cfg.train.mech_eval_every == 0)
            or step == verification_step or step == cfg.train.total_budget
        )
        raw_geom_before_step: Optional[dict[str, float | None]] = None

        if cuda_graph is not None:
            cuda_graph.replay()
            # The captured loss buffer is refreshed on replay. Keep the host
            # check outside capture, before scoring or publishing this step.
            require_finite(loss, "training loss on graph replay")
            comp_opt.step_idx += 1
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
            require_finite(loss, "training loss")
            loss.backward()

            # Review #2 M2: capture raw unmutated cos(grad, W) BEFORE comp_opt.step() mutates p.grad/W!
            if is_mech_step:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                train_wall_s += time.perf_counter() - chunk_t0
                t_m0 = time.perf_counter()
                raw_geom_before_step = compute_geometry_diagnostics(model)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                mech_wall_s += time.perf_counter() - t_m0
                chunk_t0 = time.perf_counter()

            comp_opt.step()

        do_cadence = _should_eval(step, cfg, verification_step)
        # Stop the update clock before checking the entire training split.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_wall_s += time.perf_counter() - chunk_t0

        # A first training crossing can fall between scheduled test evaluations.
        # Monitor from initialization so a relapse on the next step is observable.
        drop_happened = False
        if not do_cadence:
            t_mon0 = time.perf_counter()
            train_acc = _training_accuracy(model, dataset, cfg.loss)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            eval_wall_s += time.perf_counter() - t_mon0
            drop_happened = first_train is not None and train_acc < cfg.train.train_drop_trigger_acc
        if do_cadence or drop_happened or is_mech_step:
            if do_cadence or drop_happened:
                rec = _evaluate(step, train_wall_s, trigger_reason="train_drop" if drop_happened else "cadence")
                train_acc = rec["train_acc"]
                if rec["test_acc"] >= 0.99 and step <= cfg.train.search_budget:
                    if not first_99_seen:
                        _save_milestone("first_99", step)
                    first_99_seen = True

                # Fit training-only float64 linear probe on the first observed post-grok collapse.
                if first_99_seen and rec["test_acc"] < 0.95 and collapse_probe_result is None:
                    t_p0 = time.perf_counter()
                    collapse_probe_result = fit_float64_linear_probe(model, dataset)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    mech_wall_s += time.perf_counter() - t_p0
                    collapse_probe_result["collapse_step"] = float(step)
                    collapse_probe_result["collapse_test_acc"] = float(rec["test_acc"])
                    logger.warning(
                        "Post-grok collapse at step=%d (test_acc=%.4f) | float64 probe test_acc=%.4f",
                        step,
                        rec["test_acc"],
                        collapse_probe_result["probe_test_acc"],
                    )

                # Update earliest unbroken >=99% suffix target cleanly inside eval block (Review #2 C5).
                verification_step = compute_next_verified_target(
                    eval_history, cfg.train.search_budget, cfg.train.stability_horizon
                )

                if step <= 500 or step % 500 == 0 or drop_happened or step in (verification_step, cfg.train.total_budget):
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
                            "samples": sample_predictions(model, dataset, num_samples=6, loss_cfg=cfg.loss),
                            "hardware": _hardware_snapshot(device),
                        },
                    )

            if is_mech_step:
                t_m1 = time.perf_counter()
                # Record post-update weight geometry aligned with Fourier AND pre-update NLM gradient cosine.
                post_geom = compute_geometry_diagnostics(model, include_gradient=False)
                if raw_geom_before_step is not None:
                    post_geom["nlm_grad_weight_cos"] = raw_geom_before_step["nlm_grad_weight_cos"]
                    post_geom["abs_nlm_grad_weight_cos"] = raw_geom_before_step["abs_nlm_grad_weight_cos"]
                    post_geom["pre_update_rms_weight_norm"] = raw_geom_before_step["rms_weight_norm"]
                    post_geom["pre_update_max_spectral_norm"] = raw_geom_before_step["max_spectral_norm"]
                fourier = compute_fourier_diagnostics(model, dataset, loss_cfg=cfg.loss)
                with torch.no_grad():
                    tr_lg = predict_logits(model, dataset.train_inputs[: min(1024, n_train)], loss_cfg=cfg.loss)
                ce_err = compute_ce_zero_sum_error(
                    tr_lg, dataset.train_targets[: min(1024, n_train)], loss_cfg=cfg.loss
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                mech_wall_s += time.perf_counter() - t_m1
                mech_rec = {
                    "step": step,
                    "post_weights_step": step,
                    "geometry_weights_step": step - int(raw_geom_before_step is not None),
                    "nlm_weights_step": (step - 1) if raw_geom_before_step is not None else None,
                    **post_geom,
                    **ce_err,
                    **{k: v for k, v in fourier.items() if k != "embed_spectrum"},
                }
                _strict_json(mech_rec, "diagnostics")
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

            # §4 specifies the full budget even after a qualifying window.
            # Later drops affect full-run stability, not an already completed window.
            if step == verification_step:
                _save_milestone("verified_99", step)
                logger.info("Verified sustained >=99%% through step=%d. Continuing scheduled follow-up.", step)

        train_correct.append(round(train_acc * n_train))
        if first_train is None and train_acc >= 0.99:
            first_train = step
            _save_milestone("train_99", step)

        # Periodic atomic crash-recovery snapshot aligned on scheduled eval steps so
        # interrupted-and-resumed runs never alter the evaluation grid or drop observations.
        if do_cadence and step < cfg.train.total_budget:
            by_steps = cfg.train.checkpoint_every_steps > 0 and (step % cfg.train.checkpoint_every_steps == 0)
            by_time = (
                cfg.train.checkpoint_every_minutes > 0.0
                and (time.perf_counter() - last_snapshot_t) >= (cfg.train.checkpoint_every_minutes * 60.0)
            )
            if by_steps or by_time:
                snap_stab = compute_stability_metrics(
                    eval_history, cfg.train.search_budget, cfg.train.stability_horizon,
                    first_train_99_step=first_train,
                )
                _save_checkpoint_bundle(
                    resume_bundle_path,
                    cfg,
                    model,
                    comp_opt,
                    step,
                    train_wall_s,
                    eval_history,
                    mech_history,
                    snap_stab,
                    [],
                    {
                        "device": device.type,
                        "mode": effective_mode,
                        "train_correct_by_step": train_correct,
                        "generator": mb_gen.get_state(),
                        "permutation": perm_idx.cpu(),
                        "cursor": mb_cursor,
                        "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    },
                    collapse_probe_result,
                    extra_meta={
                        "eval_wall_s": float(eval_wall_s),
                        "mech_wall_s": float(mech_wall_s),
                        "end_to_end_wall_s": float(_current_e2e_wall_s()),
                        "milestones_saved": sorted(milestones_saved),
                        "milestone_paths": milestone_paths,
                        "init_weight_sha256": provenance_out.get("init_weight_sha256"),
                        "split_indices_sha256": provenance_out.get("split_indices_sha256"),
                    },
                )
                last_snapshot_t = time.perf_counter()
                logger.info("Saved atomic crash-recovery snapshot at step=%d -> %s", step, resume_bundle_path)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        chunk_t0 = time.perf_counter()

    # Finalize timing if loop exited without hitting an eval boundary on the last step.
    if not eval_history or eval_history[-1]["step"] != actual_steps_executed:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_wall_s += time.perf_counter() - chunk_t0
        _evaluate(actual_steps_executed, train_wall_s, trigger_reason="final")

    final_geom = compute_geometry_diagnostics(model, include_gradient=False)
    # Compare gradients only to the same parameters that produced them.
    if mech_history and int(mech_history[-1].get("step", -1)) == actual_steps_executed:
        final_geom["nlm_grad_weight_cos"] = mech_history[-1]["nlm_grad_weight_cos"]
        if final_geom["nlm_grad_weight_cos"] is not None:
            final_geom["nlm_weights_step"] = actual_steps_executed - 1
    final_fourier = compute_fourier_diagnostics(model, dataset, loss_cfg=cfg.loss)
    final_samples = sample_predictions(model, dataset, num_samples=12, loss_cfg=cfg.loss)
    stability = compute_stability_metrics(eval_history, cfg.train.search_budget, cfg.train.stability_horizon,
                                          first_train_99_step=first_train)
    ms_per_step = 1000.0 * train_wall_s / max(actual_steps_executed, 1)
    flops_per_step = estimate_step_flops(cfg.model, dataset.seq_len, dataset.num_classes, batch_size, cfg.optimizer)
    crossing = stability["t_sustained_99"]
    flops_to_grok = None if crossing is None else flops_per_step * crossing
    if crossing is not None and short_batches(crossing):
        short_cost = estimate_step_flops(cfg.model, dataset.seq_len, dataset.num_classes, remainder, cfg.optimizer)
        flops_to_grok -= short_batches(crossing) * (flops_per_step - short_cost)

    final_e2e_wall_s = float(_current_e2e_wall_s())
    summary = {
        "run_id": cfg.run_id,
        "stage": cfg.stage,
        "track": cfg.track,
        "method_label": cfg.method_label,
        "config": cfg.to_dict(),
        "provenance": provenance_out,
        "effective_execution_mode": effective_mode,
        "effective_device": device.type,
        "monitoring": "full_train_each_update_from_initialization",
        "train_correct_by_step": train_correct,
        "train_size": n_train,
        "first_train_99_step": first_train,
        "stopping_rule": "full_search_budget_plus_stability_horizon",
        "resumed_at_step": start_step if cfg.train.resume_from else None,
        "compile_warmup_s": float(compile_warmup_s),
        "steps_executed": int(actual_steps_executed),
        "steps_per_epoch": float(steps_per_epoch),
        "examples_seen": examples_seen(actual_steps_executed),
        "total_train_wall_s": float(train_wall_s),
        "total_eval_wall_s": float(eval_wall_s),
        "total_mech_wall_s": float(mech_wall_s),
        "total_end_to_end_wall_s": final_e2e_wall_s,
        "ms_per_step": float(ms_per_step),
        "flops_per_step": float(flops_per_step),
        "flops_basis": "nominal full minibatch estimate, with short batches included at actual size in the total",
        "flops_to_sustained_99": flops_to_grok,
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "stability": stability,
        "final_geometry": final_geom,
        "final_fourier": final_fourier,
        "collapse_probe": collapse_probe_result,
        "milestone_checkpoints": milestone_paths,
        "sample_predictions": final_samples,
        "hardware": _hardware_snapshot(device),
        "log_path": str(log_path),
        "eval_history": eval_history,
        "mech_history": mech_history,
    }

    # Validate nested diagnostics before emitting success, weights or a result.
    encoded = _strict_json(summary, "final summary", indent=2)
    logger.info("=== FINAL SUMMARY run_id=%s ===", cfg.run_id)
    logger.info(
        "T_train99=%s | T_first95=%s | T_first99=%s | T_sust95=%s | T_sust99=%s | T_ver99=%s | W_sust99=%s | W_ver99=%s | E2E=%.2fs | ms/step=%.3f | collapses=%d",
        stability["t_train_99"],
        stability["t_first_95"],
        stability["t_first_99"],
        stability["t_sustained_95"],
        stability["t_sustained_99"],
        stability["t_verified_99"],
        f"{stability['w_sustained_99']:.3f}s" if stability["w_sustained_99"] is not None else "DNF",
        f"{stability['w_verified_99']:.3f}s" if stability["w_verified_99"] is not None else "DNF",
        final_e2e_wall_s,
        ms_per_step,
        stability["collapse_count_after_99"],
    )
    for row in final_samples[:6]:
        logger.info("Sample: %s", row["formatted"])

    res_dir = Path(cfg.train.results_dir) / cfg.stage
    res_dir.mkdir(parents=True, exist_ok=True)
    res_path = res_dir / f"{cfg.run_id}.json"
    _atomic_write_text(res_path, encoded)
    summary["result_path"] = str(res_path)

    if cfg.train.save_checkpoint:
        ckpt_path = _save_checkpoint_bundle(
            Path(cfg.train.checkpoint_dir) / cfg.stage / f"{cfg.run_id}.pt",
            cfg,
            model,
            comp_opt,
            actual_steps_executed,
            train_wall_s,
            eval_history,
            mech_history,
            stability,
            final_samples,
            {
                "device": device.type, "mode": effective_mode,
                "train_correct_by_step": train_correct,
                "generator": mb_gen.get_state(), "permutation": perm_idx.cpu(),
                "cursor": mb_cursor, "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            },
            collapse_probe_result,
            extra_meta={
                "eval_wall_s": float(eval_wall_s),
                "mech_wall_s": float(mech_wall_s),
                "end_to_end_wall_s": final_e2e_wall_s,
                "milestones_saved": sorted(milestones_saved),
                "milestone_paths": milestone_paths,
                "init_weight_sha256": provenance_out.get("init_weight_sha256"),
                "split_indices_sha256": provenance_out.get("split_indices_sha256"),
            },
        )
        summary["checkpoint_path"] = str(ckpt_path)

    _remove_resume_bundle(resume_bundle_path)
    return summary
