"""Dedicated interleaved GPU hardware timing benchmark for H3a and H3b (Campaign v2).

Global context:
    Directly addresses `reports/reviews/2027-01-01-independent.md` (H3a/H3b) and
    `reports/preregistration-v2.md` §5:
      - Runs interleaved rounds (rotating arm order per round) to neutralize laptop
        GPU thermal drift, logging GPU temperature, SM clock, power draw, and peak VRAM
        via `nvidia-smi` before and after every timed block.
      - H3a (Algorithmic Polar Cost): Holds the exact `Go-MUON` GPU-resident harness fixed
        and varies ONLY `polar_method` (`svd` vs `polar_express` with `polar_steps` in
        `{1, 2, 3, 5}`).
      - H3b (Systems Path Cost): Holds the optimizer fixed (`adamw`, `muon`, `angular_muown`)
        and compares `eager_reference` (CPU->GPU transfer + per-step `.item()` + explicit
        dynamic causal mask) vs `gpu_resident_step_sync` vs `gpu_resident_chunk_sync` vs
        `cudagraph` vs `compile` (explicitly recorded as unavailable on Windows without
        MSVC/Triton with zero silent fallback).
      - Separately reports compile/CUDAGraph capture warmup, steady-state ms/step, and
        total end-to-end block wall clock.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fastgrok.config import (
    HAS_WINDOWS_CL,
    LossConfig,
    ModelConfig,
    OptimizerConfig,
    TaskConfig,
    configure_determinism_and_precision,
)
from fastgrok.data import build_dataset
from fastgrok.losses import compute_loss
from fastgrok.metrics import require_finite
from fastgrok.models import build_model
from fastgrok.optimizers import build_optimizer


def query_gpu_telemetry() -> dict[str, Any]:
    """Query live GPU temperature, SM clock, power draw, and memory via `nvidia-smi`."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        ).strip()
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "gpu_name": parts[0],
            "temp_c": float(parts[1]),
            "sm_clock_mhz": float(parts[2]),
            "power_w": float(parts[3]) if parts[3] not in ("[N/A]", "N/A") else None,
            "gpu_util_pct": float(parts[4]),
            "vram_used_mb": float(parts[5]),
        }
    except Exception:
        return {"gpu_name": None, "temp_c": None, "sm_clock_mhz": None, "power_w": None}


def _eager_reference_forward_with_dynamic_mask(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Reference naive forward allocating an explicit causal attention mask each step."""
    # Preserves exact NandaTransformer math while mimicking naive unoptimized PyTorch loops
    # that allocate a fresh boolean/float causal mask + explicit softmax instead of fused SDPA.
    B, T = x.shape
    h = model.token_embed(x) + model.pos_embed(torch.arange(T, device=x.device)).unsqueeze(0)  # type: ignore[attr-defined]
    mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device, dtype=h.dtype), diagonal=1)
    for layer in model.layers:  # type: ignore[attr-defined]
        qkv = layer.attn.qkv_proj(h)
        q, k, v = qkv.chunk(3, dim=-1)
        nh = layer.attn.num_heads
        hd = layer.attn.head_dim
        q = q.view(B, T, nh, hd).transpose(1, 2)
        k = k.view(B, T, nh, hd).transpose(1, 2)
        v = v.view(B, T, nh, hd).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * (hd ** -0.5) + mask
        probs = torch.softmax(scores, dim=-1)
        attn_out = (probs @ v).transpose(1, 2).contiguous().view(B, T, nh * hd)
        h = h + layer.attn.out_proj(attn_out)
        h = h + layer.mlp_out(F.relu(layer.mlp_in(h)))
    return model.unembed(h[:, -1, :])  # type: ignore[attr-defined]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_single_arm(
    *,
    arm_id: str,
    opt_cfg: OptimizerConfig,
    systems_mode: str,
    steps: int,
    warmup_steps: int,
    sync_chunk: int,
    seed: int,
    device_str: str,
) -> dict[str, Any]:
    """Execute one timed replicate of a single arm, reporting warmup, steady-state, and E2E."""
    device = configure_determinism_and_precision(seed, device_str)
    task_cfg = TaskConfig(name="mod_add_nanda", modulus=113, train_fraction=0.30, split_seed=seed, batch_size=None)
    model_cfg = ModelConfig(name="nanda_1l", d_model=128, num_heads=4, num_layers=1, d_mlp=512, mlp_bias=False)
    loss_cfg = LossConfig(name="log1p_ce")

    # Honest reporting if compile is unavailable on Windows without MSVC/Triton.
    if systems_mode == "compile" and (not HAS_WINDOWS_CL or torch._dynamo.config.disable):
        return {
            "arm_id": arm_id,
            "systems_mode": systems_mode,
            "status": "unavailable",
            "reason": "torch.compile Inductor unavailable on Windows without MSVC/Triton (zero silent fallback)",
        }

    dataset = build_dataset(task_cfg, device=device)
    configure_determinism_and_precision(seed, device.type)
    model = build_model(model_cfg, dataset.vocab_size, dataset.num_classes, dataset.seq_len, device=device)
    opt_local = OptimizerConfig(**opt_cfg.__dict__)
    opt_local.capturable = systems_mode == "cudagraph" and device.type == "cuda"
    comp_opt = build_optimizer(model, opt_local)

    cpu_x = dataset.train_inputs.detach().cpu() if systems_mode == "eager_reference" else None
    cpu_y = dataset.train_targets.detach().cpu() if systems_mode == "eager_reference" else None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    tele_before = query_gpu_telemetry() if device.type == "cuda" else {}

    t_e2e_start = time.perf_counter()
    warmup_s = 0.0
    cuda_graph: Optional[torch.cuda.CUDAGraph] = None
    captured_loss: Optional[torch.Tensor] = None
    forward_fn: Any = model

    try:
        if systems_mode == "compile":
            t0 = time.perf_counter()
            forward_fn = torch.compile(model)
            _ = forward_fn(dataset.train_inputs)
            _sync(device)
            warmup_s = time.perf_counter() - t0
        elif systems_mode == "cudagraph":
            if device.type != "cuda":
                return {"arm_id": arm_id, "systems_mode": systems_mode, "status": "unavailable", "reason": "CPU device"}
            t0 = time.perf_counter()
            side = torch.cuda.Stream(device=device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                for _ in range(3):
                    comp_opt.zero_grad()
                    lg = model(dataset.train_inputs)
                    ls = compute_loss(lg, dataset.train_targets, loss_cfg)
                    ls.backward()
                    comp_opt.step()
                    del lg, ls
                comp_opt.zero_grad()
            torch.cuda.current_stream(device).wait_stream(side)
            _sync(device)
            cuda_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph):
                comp_opt.zero_grad()
                lg = model(dataset.train_inputs)
                captured_loss = compute_loss(lg, dataset.train_targets, loss_cfg)
                captured_loss.backward()
                comp_opt.step()
            _sync(device)
            warmup_s = time.perf_counter() - t0
        else:
            # Standard CUDA/allocator warmup excluded from steady-state measurement.
            t0 = time.perf_counter()
            for _ in range(warmup_steps):
                comp_opt.zero_grad()
                comp_opt.prepare_step()
                if systems_mode == "eager_reference":
                    assert cpu_x is not None and cpu_y is not None
                    bx, by = cpu_x.to(device), cpu_y.to(device)
                    lg = _eager_reference_forward_with_dynamic_mask(model, bx)
                else:
                    lg = forward_fn(dataset.train_inputs)
                    by = dataset.train_targets
                ls = compute_loss(lg, by, loss_cfg)
                ls.backward()
                comp_opt.step()
            _sync(device)
            warmup_s = time.perf_counter() - t0

        # Steady-state timed window.
        _sync(device)
        t_ss0 = time.perf_counter()
        last_loss_val = 0.0
        for s in range(1, steps + 1):
            if cuda_graph is not None:
                cuda_graph.replay()
                comp_opt.step_idx += 1
                if s % sync_chunk == 0 or s == steps:
                    assert captured_loss is not None
                    require_finite(captured_loss, "cudagraph timed loss")
                    last_loss_val = float(captured_loss.detach().item())
            else:
                comp_opt.zero_grad()
                comp_opt.prepare_step()
                if systems_mode == "eager_reference":
                    assert cpu_x is not None and cpu_y is not None
                    bx, by = cpu_x.to(device), cpu_y.to(device)
                    lg = _eager_reference_forward_with_dynamic_mask(model, bx)
                    ls = compute_loss(lg, by, loss_cfg)
                    # Naive PyTorch loop host sync per step (.item()).
                    last_loss_val = float(ls.detach().item())
                    if not math.isfinite(last_loss_val):
                        raise FloatingPointError("Nonfinite eager loss")
                else:
                    lg = forward_fn(dataset.train_inputs)
                    ls = compute_loss(lg, dataset.train_targets, loss_cfg)
                    if systems_mode == "gpu_resident_step_sync" or s % sync_chunk == 0 or s == steps:
                        require_finite(ls, "resident timed loss")
                        last_loss_val = float(ls.detach().item())
                ls.backward()
                comp_opt.step()
                if systems_mode == "gpu_resident_step_sync":
                    _sync(device)
        _sync(device)
        steady_s = time.perf_counter() - t_ss0
        e2e_s = time.perf_counter() - t_e2e_start
        tele_after = query_gpu_telemetry() if device.type == "cuda" else {}
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0**2)) if device.type == "cuda" else 0.0
        return {
            "arm_id": arm_id,
            "systems_mode": systems_mode,
            "status": "ok",
            "steps": steps,
            "warmup_s": float(warmup_s),
            "steady_state_s": float(steady_s),
            "ms_per_step": float(1000.0 * steady_s / max(steps, 1)),
            "end_to_end_s": float(e2e_s),
            "final_loss": float(last_loss_val),
            "peak_vram_mb": peak_vram_mb,
            "telemetry_before": tele_before,
            "telemetry_after": tele_after,
        }
    finally:
        comp_opt.cleanup()


def run_benchmark(
    *,
    output_path: Path,
    rounds: int = 5,
    steps: int = 200,
    warmup_steps: int = 10,
    sync_chunk: int = 50,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run interleaved H3a and H3b hardware timing benchmarks and write strict JSON."""
    h3a_specs = [
        ("H3a_go_muon_svd", OptimizerConfig(name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, momentum=0.8, kfac_refresh_k=4, polar_method="svd", warmup_steps=0), "gpu_resident_chunk_sync"),
        ("H3a_go_muon_pe5", OptimizerConfig(name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=5, warmup_steps=0), "gpu_resident_chunk_sync"),
        ("H3a_go_muon_pe3", OptimizerConfig(name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=3, warmup_steps=0), "gpu_resident_chunk_sync"),
        ("H3a_go_muon_pe2", OptimizerConfig(name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=2, warmup_steps=0), "gpu_resident_chunk_sync"),
        ("H3a_go_muon_pe1", OptimizerConfig(name="go_muon", lr=0.04, aux_lr=4e-3, weight_decay=0.25, momentum=0.8, kfac_refresh_k=4, polar_method="polar_express", polar_steps=1, warmup_steps=0), "gpu_resident_chunk_sync"),
    ]
    adamw_opt = OptimizerConfig(name="adamw", lr=3e-3, weight_decay=2.0, warmup_steps=0)
    muon_opt = OptimizerConfig(name="muon", lr=0.10, aux_lr=4e-3, weight_decay=0.50, polar_method="polar_express", polar_steps=5, warmup_steps=0)
    ang_opt = OptimizerConfig(name="angular_muown", lr=0.10, aux_lr=4e-3, weight_decay=0.50, polar_method="polar_express", polar_steps=5, warmup_steps=0)
    h3b_specs = [
        ("H3b_adamw_eager_ref", adamw_opt, "eager_reference"),
        ("H3b_adamw_resident_step_sync", adamw_opt, "gpu_resident_step_sync"),
        ("H3b_adamw_resident_chunk_sync", adamw_opt, "gpu_resident_chunk_sync"),
        ("H3b_adamw_cudagraph", adamw_opt, "cudagraph"),
        ("H3b_adamw_compile", adamw_opt, "compile"),
        ("H3b_muon_eager_ref", muon_opt, "eager_reference"),
        ("H3b_muon_resident_step_sync", muon_opt, "gpu_resident_step_sync"),
        ("H3b_muon_resident_chunk_sync", muon_opt, "gpu_resident_chunk_sync"),
        ("H3b_muon_cudagraph", muon_opt, "cudagraph"),
        ("H3b_angmuown_eager_ref", ang_opt, "eager_reference"),
        ("H3b_angmuown_resident_step_sync", ang_opt, "gpu_resident_step_sync"),
        ("H3b_angmuown_resident_chunk_sync", ang_opt, "gpu_resident_chunk_sync"),
    ]

    all_specs = h3a_specs + h3b_specs
    raw_rounds: list[dict[str, Any]] = []
    by_arm: dict[str, list[dict[str, Any]]] = {arm_id: [] for arm_id, _, _ in all_specs}

    for r in range(rounds):
        # Rotate arm order each round to cancel thermal drift across replicates.
        rotated = all_specs[r % len(all_specs) :] + all_specs[: r % len(all_specs)]
        round_rows = []
        for arm_id, opt_cfg, mode in rotated:
            rec = benchmark_single_arm(
                arm_id=arm_id,
                opt_cfg=opt_cfg,
                systems_mode=mode,
                steps=steps,
                warmup_steps=warmup_steps,
                sync_chunk=sync_chunk,
                seed=101 + r,
                device_str=device,
            )
            rec["round"] = r
            round_rows.append(rec)
            by_arm[arm_id].append(rec)
            status = rec["status"]
            if status == "ok":
                print(
                    f"[R{r+1}/{rounds}] {arm_id:34s} | {rec['ms_per_step']:6.3f} ms/step | "
                    f"warmup={rec['warmup_s']:.3f}s | e2e={rec['end_to_end_s']:.3f}s | "
                    f"temp={rec['telemetry_after'].get('temp_c')}C",
                    flush=True,
                )
            else:
                print(f"[R{r+1}/{rounds}] {arm_id:34s} | {status}: {rec.get('reason')}", flush=True)
        raw_rounds.append({"round": r, "runs": round_rows})

    summaries: dict[str, Any] = {}
    for arm_id, recs in by_arm.items():
        ok_recs = [x for x in recs if x["status"] == "ok"]
        if not ok_recs:
            summaries[arm_id] = {"status": recs[0]["status"], "reason": recs[0].get("reason"), "n_ok": 0}
            continue
        ms_vals = [x["ms_per_step"] for x in ok_recs]
        w_vals = [x["warmup_s"] for x in ok_recs]
        e2e_vals = [x["end_to_end_s"] for x in ok_recs]
        summaries[arm_id] = {
            "status": "ok",
            "n_ok": len(ok_recs),
            "median_ms_per_step": float(np.median(ms_vals)),
            "mean_ms_per_step": float(np.mean(ms_vals)),
            "std_ms_per_step": float(np.std(ms_vals, ddof=1)) if len(ms_vals) > 1 else 0.0,
            "median_warmup_s": float(np.median(w_vals)),
            "median_end_to_end_s": float(np.median(e2e_vals)),
            "max_peak_vram_mb": float(max(x["peak_vram_mb"] for x in ok_recs)),
        }

    def _speedup(base_id: str, fast_id: str) -> Optional[float]:
        b, f = summaries.get(base_id, {}), summaries.get(fast_id, {})
        if b.get("status") != "ok" or f.get("status") != "ok":
            return None
        return float(b["median_ms_per_step"] / f["median_ms_per_step"])

    ratios = {
        "H3a_pe5_vs_svd": _speedup("H3a_go_muon_svd", "H3a_go_muon_pe5"),
        "H3a_pe3_vs_svd": _speedup("H3a_go_muon_svd", "H3a_go_muon_pe3"),
        "H3b_adamw_chunk_vs_eager": _speedup("H3b_adamw_eager_ref", "H3b_adamw_resident_chunk_sync"),
        "H3b_adamw_cudagraph_vs_eager": _speedup("H3b_adamw_eager_ref", "H3b_adamw_cudagraph"),
        "H3b_muon_chunk_vs_eager": _speedup("H3b_muon_eager_ref", "H3b_muon_resident_chunk_sync"),
        "H3b_muon_cudagraph_vs_eager": _speedup("H3b_muon_eager_ref", "H3b_muon_cudagraph"),
        "H3b_angmuown_chunk_vs_eager": _speedup("H3b_angmuown_eager_ref", "H3b_angmuown_resident_chunk_sync"),
    }

    payload = {
        "benchmark": "S5-02_hardware_timing_v2",
        "device_requested": device,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tf32_disabled": True,
        "rounds": rounds,
        "steps_per_replicate": steps,
        "warmup_steps": warmup_steps,
        "sync_chunk": sync_chunk,
        "summaries": summaries,
        "speedup_ratios": ratios,
        "raw_rounds": raw_rounds,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Campaign v2 interleaved H3a/H3b hardware timing benchmark.")
    parser.add_argument("--output", type=Path, default=Path("results/v2/timing/S5-02_hardware_timing.json"))
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--sync-chunk", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    run_benchmark(
        output_path=args.output,
        rounds=args.rounds,
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        sync_chunk=args.sync_chunk,
        device=args.device,
    )


if __name__ == "__main__":
    main()
