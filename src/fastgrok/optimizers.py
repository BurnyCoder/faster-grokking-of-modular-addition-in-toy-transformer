"""Unified optimizer factory integrating upstream libraries and Go-MUON.

Global context:
    Uses optimizer packages (`torch.optim.AdamW`, `lion_pytorch.Lion`,
    and `NVIDIA-NeMo/Emerging-Optimizers`:
    `AdaptiveMuon` [NorMuon], `MuonHyperball`, `Scion`, `SOAP`,
    `OrthogonalizedOptimizer`, `muon_utils.newton_schulz`) alongside local variants of:
      - `GoMuonOptimizer` (Che, 2026, https://arxiv.org/pdf/2608.09763 Eqs. 17-35)
        with active-token slicing in `_bwd_hook`, scale-normalized float32 Gram,
        float64 OAS shrinkage, dimension-batched float64 eigendecomposition,
        Eq. (35) aspect scaling `sqrt(max(1,m/n))`,
        float64 `B_bar` preservation across checkpoint resume, and selectable SVD vs Polar Express.
      - `AngularMuownOptimizer` (Hubler et al., 2026, arXiv:2606.23637 Alg. 1) with
        post-clip `w -> (g, U)` re-sync and decoupled radial Adam LR.
      - `CautiousAdamW` & `CautiousMuon` (Liang et al., 2024/2026, arXiv:2411.16085)
        with unscaled decay by default and a capped multiplier on the masked direction.
      - `RandomOrthogonalControlOptimizer` (random QR direction whose norm before
        aspect scaling matches a full-rank polar factor, not necessarily a polynomial).
    Float32 matrix operations request highest precision. An optional bfloat16
    Newton–Schulz path explicitly requests medium precision from the library.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
from emerging_optimizers import utils as eo_utils
from emerging_optimizers.legacy_soap.soap import SOAP as EOSOAP
from emerging_optimizers.orthogonalized_optimizers import (
    AdaptiveMuon as EOAdaptiveMuon,
    MuonHyperball as EOMuonHyperball,
    OrthogonalizedOptimizer as EOOrthogonalizedOptimizer,
    Scion as EOScion,
    muon_utils,
)
from lion_pytorch import Lion

from fastgrok.config import OptimizerConfig
from fastgrok.vendor.egd import apply_egd_preconditioner
from fastgrok.vendor.grokfast import gradfilter_ema
from fastgrok.vendor.norms import DEFAULT_SKIP_PATTERNS, UPSTREAM_SKIP_PATTERNS, clip_weight_norms
from fastgrok.vendor.orthograd import orthogonalize_gradients_to_weights


def _validate_polar(method: str, steps: int, dtype: str) -> None:
    """Reject silent algorithm substitutions in JSON manifests and direct calls."""
    # Literal annotations do not validate runtime input. A typo used to select
    # the simple polynomial, including when a run purported to use the SVD.
    # https://docs.python.org/3/library/typing.html#typing.Literal
    if method not in ("polar_express", "ns5", "svd"):
        raise ValueError(f"Unknown polar_method: {method!r}")
    if dtype not in ("float32", "bfloat16") or (method == "svd" and dtype != "float32"):
        raise ValueError(f"Unsupported polar_dtype {dtype!r} for {method}")
    if method != "svd" and (type(steps) is not int or steps < 1):
        raise ValueError("Polynomial polar_steps must be a positive integer")


def polar_factor(
    mat: torch.Tensor,
    method: str = "polar_express",
    steps: int = 5,
    polar_dtype: str = "float32",
) -> torch.Tensor:
    """Compute matrix polar factor Q(M) ~ U V^T via Polar Express, NS5, or compact SVD.

    Local explanation:
        Guards zero-norm inputs cleanly (returning zeros instead of dividing by 0 -> NaN),
        keeps input in float32 for `emerging_optimizers.muon_utils.newton_schulz` (using
        `eo_utils.fp32_matmul_precision("medium")` when `polar_dtype == "bfloat16"` per
        Review #2 C9), and scale-normalizes in float64 before exact compact SVD to avoid
        LAPACK/cuSOLVER float32 underflow at tiny post-memorization gradients.
    """
    _validate_polar(method, steps, polar_dtype)
    mat32 = mat.to(torch.float32)
    # Squaring tiny entries in float32 can underflow before normalization.
    # Only an exactly zero input should short-circuit the polar iteration.
    is_zero = mat32.abs().amax() == 0
    safe_mat = torch.where(is_zero, torch.zeros_like(mat32), mat32)

    if method == "svd":
        # Normalize in float64 before compact SVD to prevent float32 underflow.
        mat64 = safe_mat.to(torch.float64)
        n64 = torch.linalg.vector_norm(mat64).clamp(min=1e-300)
        u, _, vh = torch.linalg.svd((mat64 / n64).to(torch.float32), full_matrices=False)
        out = torch.where(is_zero, torch.zeros_like(mat32), u @ vh)
        return out.to(mat.dtype)

    coeff_type = "polar_express" if method == "polar_express" else "simple"
    # Replace exact-zero tensor with an on-device non-zero dummy (CUDAGraph-safe: no CPU->GPU copy).
    dummy = torch.zeros_like(mat32)
    dummy[:1, :1].fill_(1.0)
    ns_in = torch.where(is_zero, dummy, safe_mat)
    prec = "medium" if polar_dtype == "bfloat16" else "highest"
    with eo_utils.fp32_matmul_precision(prec):
        ns_out = muon_utils.newton_schulz(ns_in, steps=steps, coefficient_type=coeff_type)
    out = torch.where(is_zero, torch.zeros_like(mat32), ns_out)
    return out.to(mat.dtype)


def _make_eo_ortho_fn(
    polar_method: str,
    polar_steps: int,
    polar_dtype: str,
    scale_mode: str,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build zero-safe scaled orthogonalization callable for EO OrthogonalizedOptimizer.

    Local explanation:
        Supports `scale_mode="shape_scaling"` (sqrt(max(1, m/n))), `"unit"` (exact 1.0,
        Wang 2026 Lean5), and `polar_method in ("polar_express", "ns5", "svd")`.
    """

    def _fn(grad: torch.Tensor) -> torch.Tensor:
        q = polar_factor(grad, method=polar_method, steps=polar_steps, polar_dtype=polar_dtype)
        if scale_mode == "shape_scaling":
            m, n = grad.shape
            return q * math.sqrt(max(1.0, float(m) / float(n)))
        if scale_mode == "unit_rms_norm":
            m, n = grad.shape
            return q * math.sqrt(float(m) / float(n))
        return q

    return _fn


def oas_shrinkage_fp64(cov: torch.Tensor, n_samples: int, *, preserve_trace: bool = False) -> torch.Tensor:
    """Oracle Approximating Shrinkage (OAS) in float64.

    Local explanation:
        Computes the scale-invariant OAS shrinkage weight `lam` on `S_norm = S / mean_var`
        so `tr(S^2)` cannot underflow near zero training loss. When `preserve_trace=False`
        (v1 local default), returns trace-normalized `(1 - lam) S_norm + lam I`. When
        `preserve_trace=True` (Che 2026 Eqs. 17-18), rescales by `mean_var` so
        `tr(S_shrunk) == tr(S)` before backward EMA smoothing.
    """
    d = cov.shape[0]
    S = cov.to(torch.float64)
    S = 0.5 * (S + S.T)
    eye = torch.eye(d, dtype=torch.float64, device=S.device)
    mean_var = torch.trace(S) / float(d)
    bad = (~torch.isfinite(mean_var)) | (mean_var <= 1e-300)
    safe_mv = torch.where(bad, torch.ones_like(mean_var), mean_var)
    S_norm = torch.where(bad, eye, S / safe_mv)

    tr_s = float(d)
    tr_s2 = (S_norm * S_norm).sum()
    denom = (float(max(n_samples, 1)) + 1.0 - 2.0 / d) * (tr_s2 - (tr_s * tr_s) / d)
    num = (1.0 - 2.0 / d) * tr_s2 + tr_s * tr_s
    bad_denom = (~torch.isfinite(denom)) | (denom <= 1e-30) | (~torch.isfinite(S_norm).all())
    safe_denom = torch.where(bad_denom, torch.ones_like(denom), denom)
    lam = torch.where(bad_denom, torch.ones_like(denom), (num / safe_denom).clamp(0.0, 1.0))
    shrunk_norm = torch.where(bad_denom, eye, (1.0 - lam) * S_norm + lam * eye)
    if preserve_trace:
        # Preserve original trace scale while returning a zero matrix for degenerate zero input.
        return torch.where(bad, torch.zeros_like(eye), shrunk_norm * safe_mv)
    return shrunk_norm


def _unnormalized_gram_fp64(mat: torch.Tensor) -> torch.Tensor:
    """Compute true un-normalized Gram `(M^T M) / N` in float64 without float32 underflow.

    Local explanation:
        Rescales by `max_abs` in float64 before the GEMM and multiplies back by `max_abs^2`
        in float64, keeping exact relative step magnitudes down to `~1e-150` entries for
        Che (2026) Eqs. 17-22 trace-preserving backward EMA (`kfac_pre_normalize_b=False`).
    """
    d = mat.shape[-1]
    if mat.numel() == 0:
        return torch.zeros((d, d), dtype=torch.float64, device=mat.device)
    mat64 = mat.to(torch.float64)
    n_tok = max(int(mat64.shape[0]), 1)
    max_abs = mat64.abs().amax()
    is_zero = (~torch.isfinite(max_abs)) | (max_abs <= 1e-150)
    safe_scale = torch.where(is_zero, torch.ones_like(max_abs), max_abs)
    unit = torch.where(is_zero, torch.zeros_like(mat64), mat64 / safe_scale)
    gram = ((unit.T @ unit) / float(n_tok)) * (safe_scale * safe_scale)
    return torch.where(is_zero, torch.zeros((d, d), dtype=torch.float64, device=mat.device), gram)


def _normalize_spd_for_eigh(mat_fp64: torch.Tensor) -> torch.Tensor:
    """Normalize a positive-semidefinite matrix by its mean diagonal right before `eigh`.

    Global context:
        Scaling `B_bar` by a positive scalar `c` scales `P_B = B_bar^{-1/4}` by `c^{-1/4}`,
        which cancels identically inside Go-MUON's Frobenius grafting step while keeping
        `eig_floor` well-conditioned relative to the matrix scale.
    """
    d = mat_fp64.shape[0]
    eye = torch.eye(d, dtype=torch.float64, device=mat_fp64.device)
    mv = torch.trace(mat_fp64) / float(d)
    bad = (~torch.isfinite(mv)) | (mv <= 1e-300)
    safe_mv = torch.where(bad, torch.ones_like(mv), mv)
    return torch.where(bad, eye, mat_fp64 / safe_mv)


def inv_fourth_root_spd(mat_fp64: torch.Tensor, eig_floor: float = 1e-6) -> torch.Tensor:
    """Compute SPD matrix inverse fourth root `M^{-1/4}` in float64 via eigh."""
    eigvals, eigvecs = torch.linalg.eigh(mat_fp64)
    inv_quarter = eigvals.clamp(min=eig_floor).pow(-0.25)
    res = (eigvecs * inv_quarter.unsqueeze(0)) @ eigvecs.T
    return res.to(torch.float32)


def _normalized_gram_fp64(mat: torch.Tensor) -> torch.Tensor:
    """Compute scale-normalized Gram matrix `(M^T M) / N` via fast float32 GEMM -> float64.

    Local explanation:
        Casts `mat` to float32, normalizes by its max absolute entry (preventing float32
        underflow down to 1e-37), runs the `(d, N) @ (N, d)` GEMM in float32,
        and casts the resulting Gram matrix to float64 for OAS shrinkage.
    """
    d = mat.shape[-1]
    if mat.numel() == 0:
        return torch.eye(d, dtype=torch.float64, device=mat.device)
    mat32 = mat.to(torch.float32)
    n_tok = max(int(mat32.shape[0]), 1)
    max_abs = mat32.abs().amax()
    is_zero = (~torch.isfinite(max_abs)) | (max_abs <= 1e-37)
    safe_scale = torch.where(is_zero, torch.ones_like(max_abs), max_abs)
    unit = torch.where(is_zero, torch.zeros_like(mat32), mat32 / safe_scale)
    gram32 = (unit.T @ unit) / float(n_tok)
    return gram32.to(torch.float64)


def inv_fourth_root_spd_batch(mats_fp64: list[torch.Tensor], eig_floor: float = 1e-6) -> list[torch.Tensor]:
    """Compute `M^{-1/4}` using float64 eigendecomposition and float32 output.

    Local explanation:
        Stacks same-dimension `(d, d)` float64 factors into `(B, d, d)` and runs batched
        `torch.linalg.eigh`. Small CUDA factors transfer to CPU for the solve,
        adding a synchronization point within the measured optimizer step.
    """
    if not mats_fp64:
        return []
    dev = mats_fp64[0].device
    d = mats_fp64[0].shape[0]
    stacked = torch.stack(mats_fp64, dim=0)
    if dev.type == "cuda" and d <= 256:
        eigvals, eigvecs = torch.linalg.eigh(stacked.cpu())
        inv_q = eigvals.clamp(min=eig_floor).pow(-0.25)
        res = torch.bmm(eigvecs * inv_q.unsqueeze(-2), eigvecs.transpose(-1, -2)).to(
            device=dev, dtype=torch.float32
        )
    else:
        eigvals, eigvecs = torch.linalg.eigh(stacked)
        inv_q = eigvals.clamp(min=eig_floor).pow(-0.25)
        res = torch.bmm(eigvecs * inv_q.unsqueeze(-2), eigvecs.transpose(-1, -2)).to(torch.float32)
    return [res[i] for i in range(res.shape[0])]


class GoMuonOptimizer(torch.optim.Optimizer):
    """Local GO-MUON variant using a matched map and optional polynomial approximation.

    Global context:
        Adapts Che (2026, https://arxiv.org/pdf/2608.09763 Eqs. 17-35)
        with active-token hook slicing (Review #2 C3): on gated refresh steps, caches
        detached input activations `x` in `_fwd_hook`, then in `_bwd_hook` detects the
        active sequence positions whose gradients are non-zero (e.g., `t = T - 1` for final-
        token layers where `0..T-2` have exact zero gradients), slices BOTH `x` and `g`
        to active tokens before computing `cov_a`, `cov_b`, and `n_tok`, and clears `x`
        immediately. Unlike Eq. 22 the backward moment is trace-normalized before
        smoothing. Saved step counts preserve the factor refresh phase.
    """

    def __init__(
        self,
        linear_modules: list[nn.Linear],
        lr: float = 0.08,
        momentum: float = 0.8,
        weight_decay: float = 0.0,
        refresh_k: int = 4,
        beta_b: float = 0.97,
        eig_floor: float = 1e-6,
        polar_method: str = "polar_express",
        polar_steps: int = 5,
        polar_dtype: str = "float32",
        spectral_scale: bool = True,
        pre_normalize_b: bool = True,
    ) -> None:
        self.linear_modules = linear_modules
        self.pre_normalize_b = bool(pre_normalize_b)
        params = [mod.weight for mod in linear_modules]
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            refresh_k=refresh_k,
            beta_b=beta_b,
            eig_floor=eig_floor,
            polar_method=polar_method,
            polar_steps=polar_steps,
            polar_dtype=polar_dtype,
            spectral_scale=spectral_scale,
            pre_normalize_b=self.pre_normalize_b,
        )
        super().__init__(params, defaults)
        self.step_count: int = 0
        self.capture_factors: bool = True
        self._cached_x: dict[nn.Parameter, torch.Tensor] = {}
        self._last_a: dict[nn.Parameter, tuple[torch.Tensor, int]] = {}
        self._last_b: dict[nn.Parameter, tuple[torch.Tensor, int]] = {}
        self._handles: list[Any] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Attach gated forward/backward hooks capturing active-token A & B covariances."""
        for mod in self.linear_modules:
            weight = mod.weight

            def _fwd_hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], _output: Any, w=weight) -> None:
                if not self.capture_factors or not torch.is_grad_enabled():
                    return
                # Cache detached input tensor until backward identifies active token positions.
                self._cached_x[w] = inputs[0].detach()

            def _bwd_hook(module: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...], w=weight) -> None:
                if not self.capture_factors or grad_out[0] is None:
                    self._cached_x.pop(w, None)
                    return
                x = self._cached_x.pop(w, None)
                if x is None:
                    return
                g = grad_out[0].detach()
                batch_size = g.shape[0]
                # Rescale mean-reduced gradient by batch size B to recover per-example delta_i.
                g_scaled = g * float(batch_size)
                if g_scaled.ndim == 3:
                    # Identify sequence positions with non-zero gradient (Review #2 C3):
                    # eliminates 67%-75% inactive operand tokens on final-position readout layers.
                    active_pos = g_scaled.abs().amax(dim=(0, 2)) > 0
                    if bool(active_pos.any()):
                        x_act = x[:, active_pos, :]
                        g_act = g_scaled[:, active_pos, :]
                    else:
                        x_act, g_act = x, g_scaled
                else:
                    x_act, g_act = x, g_scaled
                x2d = x_act.reshape(-1, x_act.shape[-1])
                g2d = g_act.reshape(-1, g_act.shape[-1])
                n_tok = int(x2d.shape[0])
                self._last_a[w] = (_normalized_gram_fp64(x2d), n_tok)
                b_gram = _normalized_gram_fp64(g2d) if self.pre_normalize_b else _unnormalized_gram_fp64(g2d)
                self._last_b[w] = (b_gram, n_tok)

            self._handles.append(mod.register_forward_hook(_fwd_hook))
            self._handles.append(mod.register_full_backward_hook(_bwd_hook))

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._cached_x.clear()

    def prepare_step(self) -> None:
        k = self.param_groups[0]["refresh_k"]
        self.capture_factors = (self.step_count % k) == 0

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        sd["step_count"] = self.step_count
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        sd = dict(state_dict)
        self.step_count = int(sd.pop("step_count", 0))
        # Review #3 M1: PyTorch Optimizer.load_state_dict() casts all floating state tensors
        # to param.dtype (float32). Preserve exact float64 precision on `B_bar`!
        saved_b_bar: dict[int, torch.Tensor] = {}
        raw_state = sd.get("state", {})
        for idx_key, st_dict in raw_state.items():
            if isinstance(st_dict, dict) and isinstance(st_dict.get("B_bar"), torch.Tensor):
                saved_b_bar[int(idx_key)] = st_dict["B_bar"].detach().clone().to(torch.float64)
        super().load_state_dict(sd)
        for idx, p in enumerate(self.param_groups[0]["params"]):
            if idx in saved_b_bar and p in self.state:
                self.state[p]["B_bar"] = saved_b_bar[idx].to(device=p.device, dtype=torch.float64)
        self.prepare_step()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        beta = group["momentum"]
        wd = group["weight_decay"]
        k = group["refresh_k"]
        beta_b = group["beta_b"]
        eig_floor = group["eig_floor"]
        p_method = group["polar_method"]
        p_steps = group["polar_steps"]
        p_dtype = group["polar_dtype"]
        use_scale = group["spectral_scale"]

        refresh_now = (self.step_count % k) == 0
        ema_decay = beta_b ** k

        # Phase 1: Initialize states & batch exact float64 OAS + M^{-1/4} by matrix dimension.
        pending_by_dim: dict[int, list[tuple[dict[str, Any], str, torch.Tensor]]] = {}
        for w in group["params"]:
            if w.grad is None:
                continue
            m, n = w.shape
            state = self.state[w]
            if len(state) == 0:
                state["M"] = torch.zeros_like(w)
                state["P_A"] = torch.eye(n, dtype=torch.float32, device=w.device)
                state["P_B"] = torch.eye(m, dtype=torch.float32, device=w.device)
                state["B_bar"] = None
            if refresh_now and w in self._last_a and w in self._last_b:
                cov_a, n_a = self._last_a.pop(w)
                cov_b, n_b = self._last_b.pop(w)
                a_shrunk = oas_shrinkage_fp64(cov_a, n_a, preserve_trace=False)
                b_shrunk = oas_shrinkage_fp64(cov_b, n_b, preserve_trace=(not self.pre_normalize_b))
                if state["B_bar"] is None:
                    state["B_bar"] = b_shrunk
                else:
                    state["B_bar"] = ema_decay * state["B_bar"] + (1.0 - ema_decay) * b_shrunk
                pending_by_dim.setdefault(n, []).append((state, "P_A", a_shrunk))
                b_for_eigh = state["B_bar"] if self.pre_normalize_b else _normalize_spd_for_eigh(state["B_bar"])
                pending_by_dim.setdefault(m, []).append((state, "P_B", b_for_eigh))

        for entries in pending_by_dim.values():
            roots = inv_fourth_root_spd_batch([e[2] for e in entries], eig_floor=eig_floor)
            for (st, key, _), root in zip(entries, roots):
                st[key] = root

        # Phase 2: Matched map-back polar step per matrix parameter.
        for w in group["params"]:
            if w.grad is None:
                continue
            g = w.grad
            m, n = w.shape
            state = self.state[w]

            buf_m = state["M"]
            buf_m.mul_(beta).add_(g, alpha=1.0 - beta)
            m_hat = (1.0 - beta) * g + beta * buf_m

            p_a = state["P_A"]
            p_b = state["P_B"]
            c_mat = p_b @ m_hat @ p_a
            q_mat = polar_factor(c_mat, method=p_method, steps=p_steps, polar_dtype=p_dtype)
            d0 = p_b @ q_mat @ p_a
            d0_norm = torch.linalg.vector_norm(d0)
            # Zero-sync GPU guard: if d0_norm == 0 (exact zero grad), update is exact 0.
            is_zero = d0_norm <= 1e-30
            d_graft = torch.where(
                is_zero,
                torch.zeros_like(d0),
                d0 * (math.sqrt(min(m, n)) / d0_norm.clamp(min=1e-12)),
            )
            scale = math.sqrt(max(1.0, float(m) / float(n))) if use_scale else 1.0
            if wd > 0.0:
                w.mul_(1.0 - lr * wd)
            w.add_(d_graft, alpha=-lr * scale)

        self.step_count += 1
        self.prepare_step()
        return loss


class AngularMuownOptimizer(torch.optim.Optimizer):
    """AngularMuown: Oblique-manifold Muon with explicit angular schedule (Hubler et al. 2026).

    Global context:
        Adapts Algorithm 1 of Hubler et al. (2026, https://arxiv.org/pdf/2606.23637),
        re-syncing `g = ||W||_row` and `U = W / g` from `w` at the start of every step
        so post-step `RowClip` never drifts out of sync with internal state (Review #2 C7),
        and decoupling `radial_lr` (`aux_lr`) + `beta1=0.9` for the radial Adam scale update.
    """

    def __init__(
        self,
        params,
        lr: float = 0.04,
        radial_lr: float = 1e-3,
        momentum: float = 0.95,
        radial_beta1: float = 0.9,
        beta2: float = 0.98,
        weight_decay: float = 0.0,
        radial_weight_decay: Optional[float] = None,
        angular_c: float = 0.001,
        angular_p: float = 1.0,
        angular_warmup: int = 100,
        polar_method: str = "polar_express",
        polar_steps: int = 5,
        polar_dtype: str = "float32",
    ) -> None:
        defaults = dict(
            lr=lr,
            radial_lr=radial_lr,
            momentum=momentum,
            radial_beta1=radial_beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            radial_weight_decay=weight_decay if radial_weight_decay is None else radial_weight_decay,
            angular_c=angular_c,
            angular_p=angular_p,
            angular_warmup=angular_warmup,
            polar_method=polar_method,
            polar_steps=polar_steps,
            polar_dtype=polar_dtype,
        )
        super().__init__(params, defaults)
        self.step_count = 0

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        sd["step_count"] = self.step_count
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        sd = dict(state_dict)
        self.step_count = int(sd.pop("step_count", 0))
        super().load_state_dict(sd)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.step_count += 1
        t = self.step_count
        for group in self.param_groups:
            lr = group["lr"]
            radial_lr = group["radial_lr"]
            mom = group["momentum"]
            r_beta1 = group["radial_beta1"]
            beta2 = group["beta2"]
            wd = group["radial_weight_decay"]
            c = group["angular_c"]
            p_exp = group["angular_p"]
            tw = group["angular_warmup"]
            kappa = 1.0 if t <= tw else (1.0 + c * (t - tw)) ** (-p_exp)
            for w in group["params"]:
                if w.grad is None or w.ndim != 2:
                    continue
                grad = w.grad
                m, n = w.shape
                state = self.state[w]
                # Re-sync radial norms g and directions U directly from current w (Review #2 C7).
                g_scale = w.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                u = w / g_scale
                if len(state) == 0:
                    state["M"] = torch.zeros_like(w)
                    state["m_g"] = torch.zeros_like(g_scale)
                    state["v_g"] = torch.zeros_like(g_scale)
                # Radial gradient diag(G U^T) and Riemannian tangent gradient (Eq. 3).
                grad_g = (grad * u).sum(dim=-1, keepdim=True)
                grad_u = g_scale * (grad - grad_g * u)
                # Ambient momentum + Nesterov orthogonalization (zero-safe inside polar_factor).
                buf_m = state["M"]
                buf_m.mul_(mom).add_(grad_u)
                o_mat = polar_factor(
                    grad_u + mom * buf_m,
                    method=group["polar_method"],
                    steps=group["polar_steps"],
                    polar_dtype=group["polar_dtype"],
                )
                s_mn = math.sqrt(max(1.0, float(m) / float(n)))
                u_new = u - (lr * kappa * s_mn) * o_mat
                u = u_new / u_new.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                # The radial Adam rate is constant. The composite warmup affects
                # group["lr"] (directions and auxiliary AdamW), not radial_lr.
                m_g = state["m_g"]
                v_g = state["v_g"]
                m_g.mul_(r_beta1).add_(grad_g, alpha=1.0 - r_beta1)
                v_g.mul_(beta2).addcmul_(grad_g, grad_g, value=1.0 - beta2)
                m_hat = m_g / (1.0 - r_beta1 ** t)
                v_hat = v_g / (1.0 - beta2 ** t)
                if wd > 0.0:
                    g_scale = g_scale * (1.0 - radial_lr * wd)
                g_scale = (g_scale - radial_lr * (m_hat / (v_hat.sqrt() + 1e-8))).clamp(min=1e-6)
                state["g"] = g_scale
                state["U"] = u
                w.copy_(g_scale * u)
        return loss


class CautiousAdamW(torch.optim.Optimizer):
    """Cautious AdamW with optional decay scaling and a capped mask multiplier."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
        weight_decay: float = 1.0,
        scale_wd: bool = False,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, scale_wd=scale_wd)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            scale_wd = group["scale_wd"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                m = state["exp_avg"]
                v = state["exp_avg_sq"]
                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                m_hat = m / (1.0 - beta1 ** t)
                v_hat = v / (1.0 - beta2 ** t)
                u = m_hat / (v_hat.sqrt() + eps)
                # GPU-only clamped scaling (caps at 100x matching C-Optim, zero `.item()` sync).
                mask = (u * g > 0).to(g.dtype)
                scale = 1.0 / mask.mean().clamp(min=1e-2)
                if wd > 0.0:
                    if scale_wd:
                        p.mul_(1.0 - (lr * wd) * scale)
                    else:
                        p.mul_(1.0 - lr * wd)
                p.add_((u * mask) * scale, alpha=-lr)
        return loss


class CautiousMuon(torch.optim.Optimizer):
    """Cautious Muon with unscaled decoupled decay and a capped mask multiplier."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        nesterov: bool = True,
        polar_method: str = "polar_express",
        polar_steps: int = 5,
        polar_dtype: str = "float32",
        spectral_scale: bool = True,
        cautious_rescale: str = "active_frac",
    ) -> None:
        if cautious_rescale not in ("active_frac", "frobenius_match", "none"):
            raise ValueError(f"Unknown cautious_rescale: {cautious_rescale!r}")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            polar_method=polar_method,
            polar_steps=polar_steps,
            polar_dtype=polar_dtype,
            spectral_scale=spectral_scale,
            cautious_rescale=cautious_rescale,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            nesterov = group["nesterov"]
            rescale_mode = group["cautious_rescale"]
            for p in group["params"]:
                if p.grad is None or p.ndim != 2:
                    continue
                g = p.grad
                m, n = p.shape
                state = self.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)
                src = g + beta * buf if nesterov else buf
                u = polar_factor(
                    src,
                    method=group["polar_method"],
                    steps=group["polar_steps"],
                    polar_dtype=group["polar_dtype"],
                )
                mask = (u * g > 0).to(g.dtype)
                masked = u * mask
                if rescale_mode == "active_frac":
                    c_scale = 1.0 / mask.mean().clamp(min=1e-2)
                    upd = masked * c_scale
                elif rescale_mode == "frobenius_match":
                    # Preserve exact Frobenius norm ||u||_F of the unmasked polar factor.
                    u_norm = torch.linalg.vector_norm(u)
                    m_norm = torch.linalg.vector_norm(masked)
                    upd = torch.where(
                        m_norm <= 1e-12,
                        torch.zeros_like(masked),
                        masked * (u_norm / m_norm.clamp(min=1e-12)),
                    )
                else:
                    upd = masked
                aspect = math.sqrt(max(1.0, float(m) / float(n))) if group["spectral_scale"] else 1.0
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd, alpha=-lr * aspect)
        return loss


class RandomOrthogonalControlOptimizer(torch.optim.Optimizer):
    """Negative control replacing polar orthogonalization with random semi-orthogonal matrices."""

    def __init__(self, params, lr: float = 0.02, weight_decay: float = 0.1, haar_correct: bool = False) -> None:
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, haar_correct=bool(haar_correct)))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            haar_correct = group["haar_correct"]
            for p in group["params"]:
                if p.grad is None or p.ndim != 2:
                    continue
                m, n = p.shape
                rand_mat = torch.randn((max(m, n), min(m, n)), device=p.device, dtype=torch.float32)
                q, r = torch.linalg.qr(rand_mat, mode="reduced")
                if haar_correct:
                    # Mezzadri (2007, arXiv:math-ph/0609050 p. 18) diagonal sign correction
                    # removes LAPACK/cuSOLVER QR sign bias to obtain Haar-uniform orientation.
                    diag_r = torch.diagonal(r, 0)
                    signs = torch.where(diag_r >= 0, torch.ones_like(diag_r), -torch.ones_like(diag_r))
                    q = q * signs.unsqueeze(0)
                if m < n:
                    q = q.T
                aspect = math.sqrt(max(1.0, float(m) / float(n)))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(q.to(p.dtype), alpha=-lr * aspect)
        return None


class CompositeOptimizer:
    """Unified multi-group optimizer orchestrating pre-step filters, warmup, and RowClip."""

    def __init__(
        self,
        model: nn.Module,
        optimizers: list[torch.optim.Optimizer],
        cfg: OptimizerConfig,
        interface_params: list[nn.Parameter],
        hidden_matrix_params: list[nn.Parameter],
    ) -> None:
        self.model = model
        self.optimizers = optimizers
        self.cfg = cfg
        self.interface_params = interface_params
        self.hidden_matrix_params = hidden_matrix_params
        self.step_idx: int = 0
        self._grokfast_state: Optional[dict[str, torch.Tensor]] = None
        self._base_lrs: list[list[float]] = [
            [float(g["lr"]) for g in opt.param_groups] for opt in optimizers
        ]
        self._base_radial_lrs: list[list[Optional[float]]] = [
            [float(g["radial_lr"]) if "radial_lr" in g else None for g in opt.param_groups]
            for opt in optimizers
        ]
        self.go_muon: Optional[GoMuonOptimizer] = next(
            (o for o in optimizers if isinstance(o, GoMuonOptimizer)), None
        )

    def zero_grad(self) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=True)

    def prepare_step(self) -> None:
        if self.go_muon is not None:
            self.go_muon.prepare_step()

    def _apply_warmup(self) -> None:
        w = self.cfg.warmup_steps
        if w <= 0:
            return
        factor = 1.0 if (self.step_idx + 1) >= w else float(self.step_idx + 1) / float(w)
        for opt, base_lrs, base_rad_lrs in zip(self.optimizers, self._base_lrs, self._base_radial_lrs):
            for group, base_lr, base_rad in zip(opt.param_groups, base_lrs, base_rad_lrs):
                group["lr"] = base_lr * factor
                if self.cfg.angular_warmup_radial and base_rad is not None:
                    group["radial_lr"] = base_rad * factor

    def step(self) -> None:
        self._apply_warmup()

        if self.cfg.name == "grokfast_ema" or self.cfg.use_grokfast_ema:
            self._grokfast_state = gradfilter_ema(
                self.model,
                grads=self._grokfast_state,
                alpha=self.cfg.grokfast_alpha,
                lamb=self.cfg.grokfast_lamb,
            )
        if self.cfg.name in ("orthograd_adamw", "orthograd_sgd"):
            orthogonalize_gradients_to_weights(self.model.parameters(), rescale=True)
        elif self.cfg.use_orthograd_interface:
            orthogonalize_gradients_to_weights(self.interface_params, rescale=True)

        if self.cfg.name == "egd_rsvd":
            apply_egd_preconditioner(self.hidden_matrix_params, rank_svd=self.cfg.egd_rank)
        elif self.cfg.name == "egd_svd":
            apply_egd_preconditioner(self.hidden_matrix_params, rank_svd=None)
        elif self.cfg.name == "gradnorm_adamw":
            # Zero-sync GPU-only plain L2 gradient normalization (Zhou et al. 2025 §3.2).
            with torch.no_grad():
                grads = [p.grad for p in self.model.parameters() if p.grad is not None]
                if grads:
                    total_norm = torch.sqrt(sum((g.square().sum() for g in grads), grads[0].new_zeros(())))
                    scale = self.cfg.gradnorm_c / total_norm.clamp(min=1e-12)
                    for g in grads:
                        g.mul_(scale)

        for opt in self.optimizers:
            opt.step()

        # Post-step per-row L2 weight norm clipping on decoder weights.
        if self.cfg.row_clip_max_norm is not None and self.cfg.row_clip_max_norm > 0.0:
            skip_pats = DEFAULT_SKIP_PATTERNS if self.cfg.row_clip_skip_pos else UPSTREAM_SKIP_PATTERNS
            clip_weight_norms(
                self.model,
                max_norm=self.cfg.row_clip_max_norm,
                skip_patterns=skip_pats,
                clip_1d=self.cfg.row_clip_1d,
            )

        self.step_idx += 1

    def cleanup(self) -> None:
        if self.go_muon is not None:
            self.go_muon.remove_hooks()

    def state_dict(self) -> dict[str, Any]:
        return {
            "step_idx": self.step_idx,
            "grokfast_state": self._grokfast_state,
            "optimizers": [opt.state_dict() for opt in self.optimizers],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore all branches and move EMA tensors to their parameters after CPU loading."""
        if len(state["optimizers"]) != len(self.optimizers):
            raise ValueError("Checkpoint optimizer count differs from the current optimizer count")
        # Grokfast buffers live outside torch.optim's state loading machinery.
        # https://docs.pytorch.org/docs/2.11/generated/torch.Tensor.to.html
        ema = state.get("grokfast_state")
        if ema is not None:
            params = dict(self.model.named_parameters())
            ema = {name: buf.to(params[name], copy=True) for name, buf in ema.items()}
        self.step_idx = int(state["step_idx"])
        self._grokfast_state = ema
        for opt, sd in zip(self.optimizers, state["optimizers"]):
            opt.load_state_dict(sd)


def _split_model_parameters(
    model: nn.Module,
    include_embed_head_in_matrix: bool = False,
) -> tuple[list[nn.Linear], list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Partition parameters into hidden 2D linear modules/weights, auxiliary params, and interface params."""
    hidden_linears: list[nn.Linear] = model.hidden_matrix_modules()  # type: ignore[attr-defined]
    hidden_weight_ids = {id(m.weight) for m in hidden_linears}
    interface_names = ("token_embed", "pos_embed", "token_embeddings", "position_embeddings", "unembed", "head")

    matrix_params: list[nn.Parameter] = []
    aux_params: list[nn.Parameter] = []
    interface_params: list[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_iface = any(tok in name for tok in interface_names)
        if is_iface:
            interface_params.append(p)
        if id(p) in hidden_weight_ids or (include_embed_head_in_matrix and is_iface and p.ndim == 2):
            matrix_params.append(p)
        else:
            aux_params.append(p)
    return hidden_linears, matrix_params, aux_params, interface_params


def build_optimizer(model: nn.Module, cfg: OptimizerConfig) -> CompositeOptimizer:
    """Construct the requested upstream optimizer or explicitly documented variant."""
    # Fail before any parameter mutation or hook registration. The two local
    # lookaheads are fixed by Che Eq. 31 and Hübler et al. Algorithm 1.
    if cfg.name in ("muon", "lean5", "normuon", "muon_hyperball", "angular_muown", "c_muon", "go_muon", "scion"):
        _validate_polar(cfg.polar_method, cfg.polar_steps, cfg.polar_dtype)
    if cfg.name in ("go_muon", "angular_muown") and not cfg.nesterov:
        raise ValueError(f"{cfg.name} requires nesterov=True")
    if cfg.name == "c_muon" and cfg.cautious_scale_wd:
        raise ValueError("c_muon requires cautious_scale_wd=False (only c_adamw supports scaling decay)")
    if cfg.name == "c_muon" and cfg.cautious_rescale not in ("active_frac", "frobenius_match", "none"):
        raise ValueError(f"Unknown cautious_rescale: {cfg.cautious_rescale!r}")
    if cfg.name == "go_muon" and cfg.apply_spectral_to_embed_head:
        raise ValueError("go_muon requires hidden nn.Linear modules; set apply_spectral_to_embed_head=False")
    if cfg.name == "muon_hyperball" and cfg.row_clip_max_norm is not None and cfg.row_clip_max_norm > 0.0:
        raise ValueError("muon_hyperball fixes global Frobenius norm and conflicts with per-row RowClip")

    hidden_linears, matrix_params, aux_params, interface_params = _split_model_parameters(
        model, include_embed_head_in_matrix=cfg.apply_spectral_to_embed_head
    )

    def _make_aux_adamw(params: list[nn.Parameter]) -> torch.optim.AdamW:
        return torch.optim.AdamW(
            params,
            lr=cfg.aux_lr,
            betas=(cfg.beta1, cfg.beta2),
            weight_decay=cfg.aux_weight_decay,
            capturable=cfg.capturable,
        )

    optimizers: list[torch.optim.Optimizer] = []
    name = cfg.name

    if name in ("adamw", "orthograd_adamw", "grokfast_ema", "egd_rsvd", "egd_svd", "gradnorm_adamw"):
        optimizers.append(
            torch.optim.AdamW(
                model.parameters(),
                lr=cfg.lr,
                betas=(cfg.beta1, cfg.beta2),
                weight_decay=cfg.weight_decay,
                capturable=cfg.capturable,
            )
        )
    elif name == "orthograd_sgd":
        optimizers.append(
            torch.optim.SGD(
                model.parameters(),
                lr=cfg.lr,
                momentum=cfg.momentum,
                weight_decay=cfg.weight_decay,
            )
        )
    elif name == "lion":
        # CRITICAL (Review #2 C1): In lion-pytorch, decoupled_weight_decay=False ALREADY
        # applies standard `p.mul_(1 - lr * wd)`; True divides wd by init_lr (1000x blowup!).
        optimizers.append(
            Lion(
                model.parameters(),
                lr=cfg.lr,
                betas=(cfg.beta1, cfg.beta2),
                weight_decay=cfg.weight_decay,
                decoupled_weight_decay=False,
            )
        )
    elif name == "c_adamw":
        optimizers.append(
            CautiousAdamW(
                model.parameters(),
                lr=cfg.lr,
                betas=(cfg.beta1, cfg.beta2),
                weight_decay=cfg.weight_decay,
                scale_wd=cfg.cautious_scale_wd,
            )
        )
    elif name in ("muon", "lean5"):
        # Review #2 C2: Use exact `shape_scaling` (sqrt(max(1, m/n))) for Muon and exact
        # unit `1.0` scale for Wang (2026) Lean5, via zero-safe polar_factor + EO OrthogonalizedOptimizer.
        scale_mode = "shape_scaling" if (cfg.spectral_scale and name != "lean5") else "unit"
        optimizers.append(
            EOOrthogonalizedOptimizer(
                matrix_params,
                lr=cfg.lr,
                momentum=cfg.momentum,
                weight_decay=cfg.weight_decay,
                nesterov=cfg.nesterov,
                weight_decay_method="decoupled",
                fp32_matmul_prec="highest",
                scaled_orthogonalize_fn=_make_eo_ortho_fn(
                    cfg.polar_method, cfg.polar_steps, cfg.polar_dtype, scale_mode
                ),
            )
        )
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "normuon":
        # Review #2 C2: Use exact `shape_scaling` (not `spectral` = sqrt(max(m, n))) and zero-safe fn.
        # IMPORTANT: AdaptiveMuon.step() applies `_apply_muon_scale` AFTER moment2 normalization,
        # so `scaled_orthogonalize_fn` MUST return raw unscaled orthogonalized grads (`"unit"`).
        coeff = "polar_express" if cfg.polar_method == "polar_express" else "simple"
        normuon_opt = EOAdaptiveMuon(
            matrix_params,
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
            nesterov=cfg.nesterov,
            weight_decay_method="decoupled",
            fp32_matmul_prec="highest",
            coefficient_type=coeff,
            num_ns_steps=cfg.polar_steps,
            scale_mode="shape_scaling",
            extra_scale_factor=1.0,
            moment2_method="normuon",
            beta2=0.95,
        )
        normuon_opt.scaled_orthogonalize_fn = _make_eo_ortho_fn(
            cfg.polar_method,
            cfg.polar_steps,
            cfg.polar_dtype,
            "unit",
        )
        if not cfg.spectral_scale:
            normuon_opt._apply_muon_scale = lambda update, _m, _n: update  # type: ignore[method-assign]
        optimizers.append(normuon_opt)
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "muon_hyperball":
        coeff = "polar_express" if cfg.polar_method == "polar_express" else "simple"
        for p in matrix_params:
            rad = float(cfg.hyperball_radius) if cfg.hyperball_radius is not None else float(p.detach().norm().item())
            if cfg.hyperball_radius is not None:
                with torch.no_grad():
                    p.mul_(rad / p.norm().clamp(min=1e-12))
            hb = EOMuonHyperball(
                [p],
                lr=cfg.lr,
                momentum=cfg.momentum,
                weight_decay=0.0,
                nesterov=cfg.nesterov,
                fp32_matmul_prec="highest",
                coefficient_type=coeff,
                num_ns_steps=cfg.polar_steps,
                scale_mode="shape_scaling",
                hyperball_radius=rad,
                extra_scale_factor=1.0,
            )
            hb.scaled_orthogonalize_fn = _make_eo_ortho_fn(
                cfg.polar_method, cfg.polar_steps, cfg.polar_dtype, "shape_scaling"
            )
            optimizers.append(hb)
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "angular_muown":
        optimizers.append(
            AngularMuownOptimizer(
                matrix_params,
                lr=cfg.lr,
                radial_lr=cfg.aux_lr,
                momentum=cfg.momentum,
                radial_beta1=cfg.beta1,
                beta2=cfg.beta2,
                weight_decay=cfg.weight_decay,
                radial_weight_decay=cfg.angular_radial_wd,
                angular_c=cfg.angular_c,
                angular_p=cfg.angular_p,
                angular_warmup=cfg.angular_warmup,
                polar_method=cfg.polar_method,
                polar_steps=cfg.polar_steps,
                polar_dtype=cfg.polar_dtype,
            )
        )
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "c_muon":
        optimizers.append(
            CautiousMuon(
                matrix_params,
                lr=cfg.lr,
                momentum=cfg.momentum,
                weight_decay=cfg.weight_decay,
                nesterov=cfg.nesterov,
                polar_method=cfg.polar_method,
                polar_steps=cfg.polar_steps,
                polar_dtype=cfg.polar_dtype,
                spectral_scale=cfg.spectral_scale,
                cautious_rescale=cfg.cautious_rescale,
            )
        )
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "go_muon":
        optimizers.append(
            GoMuonOptimizer(
                hidden_linears,
                lr=cfg.lr,
                momentum=cfg.momentum,
                weight_decay=cfg.weight_decay,
                refresh_k=cfg.kfac_refresh_k,
                beta_b=cfg.kfac_beta_b,
                eig_floor=cfg.kfac_eig_floor,
                polar_method=cfg.polar_method,
                polar_steps=cfg.polar_steps,
                polar_dtype=cfg.polar_dtype,
                spectral_scale=cfg.spectral_scale,
                pre_normalize_b=cfg.kfac_pre_normalize_b,
            )
        )
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "soap":
        # Review #2 M4: pass qr_fp32_matmul_prec="highest" so SOAP never re-enables TF32!
        optimizers.append(
            EOSOAP(
                matrix_params,
                lr=cfg.lr,
                betas=(cfg.beta1, cfg.beta2),
                weight_decay=cfg.weight_decay,
                weight_decay_method="decoupled",
                fp32_matmul_prec="highest",
                qr_fp32_matmul_prec="highest",
            )
        )
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "scion":
        coeff = "polar_express" if cfg.polar_method == "polar_express" else "simple"
        sc = EOScion(
            matrix_params,
            lr=cfg.lr,
            momentum=cfg.momentum,
            fp32_matmul_prec="highest",
            coefficient_type=coeff,
            num_ns_steps=cfg.polar_steps,
        )
        sc.scaled_orthogonalize_fn = _make_eo_ortho_fn(
            cfg.polar_method, cfg.polar_steps, cfg.polar_dtype, "unit_rms_norm"
        )
        optimizers.append(sc)
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "random_ortho":
        optimizers.append(
            RandomOrthogonalControlOptimizer(
                matrix_params,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                haar_correct=cfg.haar_correct,
            )
        )
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    else:
        raise ValueError(f"Unknown optimizer name: {name}")

    return CompositeOptimizer(
        model=model,
        optimizers=optimizers,
        cfg=cfg,
        interface_params=interface_params,
        hidden_matrix_params=matrix_params,
    )
