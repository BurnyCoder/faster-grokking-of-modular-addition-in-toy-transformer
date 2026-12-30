"""Unified optimizer factory integrating upstream libraries and Go-MUON.

Global context:
    Directly reuses verified upstream optimizer packages (`torch.optim.AdamW`,
    `torch.optim.Muon`, `lion_pytorch.Lion`, and `NVIDIA-NeMo/Emerging-Optimizers`:
    `Muon`, `AdaptiveMuon` [NorMuon], `MuonHyperball`, `Muown`, `Scion`, `SOAP`,
    `muon_utils.newton_schulz` with `polar_express`/`simple` coefficients) alongside
    faithful implementations of:
      - `GoMuonOptimizer` (Che, 2026, arXiv:2608.09763 Eqs. 17-35) with Review #1 C7
        hardening: per-example `grad_output * B` rescaling, float64 trace-normalized
        OAS shrinkage (preventing float32 underflow-to-NaN near interpolation), Eq. (35)
        aspect scaling `sqrt(max(1, m/n))`, and selectable exact-SVD vs. Polar Express.
      - `AngularMuownOptimizer` (Hubler et al., 2026, arXiv:2606.23637 Alg. 1).
      - `CautiousAdamW` & `CautiousMuon` (Liang et al., 2024/2026, arXiv:2411.16085)
        with strictly unscaled decoupled weight decay by default (fixing Alg. 2 L13).
      - `RandomOrthogonalOptimizer` (negative control of matched Frobenius norm).
    Always passes `fp32_matmul_prec="highest"` to Emerging-Optimizers so TF32 stays off.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
from emerging_optimizers.contrib.muown import Muown as EOMuown
from emerging_optimizers.legacy_soap.soap import SOAP as EOSOAP
from emerging_optimizers.orthogonalized_optimizers import (
    AdaptiveMuon as EOAdaptiveMuon,
    Muon as EOMuon,
    MuonHyperball as EOMuonHyperball,
    Scion as EOScion,
    muon_utils,
)
from lion_pytorch import Lion

from fastgrok.config import OptimizerConfig
from fastgrok.vendor.egd import apply_egd_preconditioner
from fastgrok.vendor.grokfast import gradfilter_ema
from fastgrok.vendor.norms import clip_weight_norms
from fastgrok.vendor.orthograd import orthogonalize_gradients_to_weights


def polar_factor(
    mat: torch.Tensor,
    method: str = "polar_express",
    steps: int = 5,
    polar_dtype: str = "float32",
) -> torch.Tensor:
    """Compute matrix polar factor Q(M) ~ U V^T via Polar Express, NS5, or compact SVD.

    Local explanation:
        Dispatches to `emerging_optimizers.orthogonalized_optimizers.muon_utils.newton_schulz`
        with minimax `polar_express` coefficients (Amsel et al., 2025, arXiv:2505.16932),
        Jordan `simple` quintic `(3.4445, -4.7750, 2.0315)`, or exact compact `torch.linalg.svd`.
    Global context:
        Using upstream `muon_utils.newton_schulz` guarantees exact verified polynomial
        coefficients without manual transcription drift.
    """
    if method == "svd":
        u, _, vh = torch.linalg.svd(mat.to(torch.float32), full_matrices=False)
        return (u @ vh).to(mat.dtype)
    coeff_type = "polar_express" if method == "polar_express" else "simple"
    work_dtype = torch.bfloat16 if polar_dtype == "bfloat16" else torch.float32
    out = muon_utils.newton_schulz(
        mat.to(work_dtype),
        steps=steps,
        coefficient_type=coeff_type,
    )
    return out.to(mat.dtype)


def oas_shrinkage_fp64(cov: torch.Tensor, n_samples: int) -> torch.Tensor:
    """Scale-invariant Oracle Approximating Shrinkage (OAS) in IEEE-754 float64.

    Local explanation:
        Casts empirical covariance `cov` (d x d) to float64, normalizes by its mean
        diagonal variance `tr(S)/d` so `tr(S_norm) = d` (preventing float32/float64
        underflow of `tr(S^2)` near zero training loss!), applies Chen et al. (2010) /
        Che (2026, arXiv:2608.09763 Eq. 17-18) OAS shrinkage, and returns the shrunk
        unit-mean-variance SPD matrix in float64.
    Global context:
        Resolves Adversarial Review #1 C7: both OAS shrinkage weight lambda(S, N) and
        Go-MUON's Frobenius-grafted spectral update are invariant to positive scalar
        rescaling of the curvature factors.
    """
    d = cov.shape[0]
    S = cov.to(torch.float64)
    # Symmetrize against tiny floating-point asymmetry.
    S = 0.5 * (S + S.T)
    mean_var = float(torch.trace(S).item()) / float(d)
    eye = torch.eye(d, dtype=torch.float64, device=S.device)
    if not math.isfinite(mean_var) or mean_var <= 1e-300:
        return eye
    S_norm = S / mean_var
    tr_s = float(d)
    tr_s2 = float((S_norm * S_norm).sum().item())
    denom = (float(n_samples) + 1.0 - 2.0 / d) * (tr_s2 - (tr_s * tr_s) / d)
    if not math.isfinite(denom) or denom <= 1e-30:
        lam = 1.0
    else:
        num = (1.0 - 2.0 / d) * tr_s2 + tr_s * tr_s
        lam = max(0.0, min(1.0, num / denom))
    return (1.0 - lam) * S_norm + lam * eye


def inv_fourth_root_spd(mat_fp64: torch.Tensor, eig_floor: float = 1e-6) -> torch.Tensor:
    """Compute SPD matrix inverse fourth root `M^{-1/4}` in float64 via eigh.

    Local explanation:
        Performs symmetric eigendecomposition `M = Q diag(e) Q^T`, clamps eigenvalues
        below `eig_floor` (handling softmax Fisher null space per Che 2608.09763 §3.1),
        and reconstructs `Q diag(e^{-1/4}) Q^T` returned in float32.
    """
    eigvals, eigvecs = torch.linalg.eigh(mat_fp64)
    inv_quarter = eigvals.clamp(min=eig_floor).pow(-0.25)
    res = (eigvecs * inv_quarter.unsqueeze(0)) @ eigvecs.T
    return res.to(torch.float32)


class GoMuonOptimizer(torch.optim.Optimizer):
    """Curvature-weighted matched spectral oracle optimizer (Go-MUON).

    Global context:
        Implements Che (2026, "Second-Order Muon Done Right", arXiv:2608.09763 Eqs. 17-35):
          - Hook-gated every `refresh_k` steps: collects empirical activation covariance
            A_hat = (1/N) X^T X and per-example backprop covariance B_hat = (1/N) dY^T dY,
            applies float64 trace-normalized OAS shrinkage, sample-and-hold A_t (no EMA),
            backward EMA B_bar_t = beta_b^K B_bar_{t-K} + (1 - beta_b^K) B_t, and computes
            P_A = A_t^{-1/4}, P_B = B_bar_t^{-1/4}.
          - Every step: M_t = beta M_{t-1} + (1 - beta) G_t; M_hat = (1 - beta) G_t + beta M_t;
            C_t = P_B M_hat P_A; D0_t = P_B Polar(C_t) P_A; Frobenius graft
            D_t = D0_t * sqrt(min(m, n)) / ||D0_t||_F; W <- (1 - lr*wd) W - lr * scale * D_t
            with Eq. (35) aspect ratio scale = sqrt(max(1, m/n)).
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
    ) -> None:
        self.linear_modules = linear_modules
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
        )
        super().__init__(params, defaults)
        self.step_count: int = 0
        self.capture_factors: bool = True
        self._last_a: dict[nn.Parameter, tuple[torch.Tensor, int]] = {}
        self._last_b: dict[nn.Parameter, tuple[torch.Tensor, int]] = {}
        self._handles: list[Any] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Attach gated forward/backward hooks to capture activation & grad covariances."""
        for mod in self.linear_modules:
            weight = mod.weight

            def _fwd_hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], _output: Any, w=weight) -> None:
                if not self.capture_factors or not torch.is_grad_enabled():
                    return
                x = inputs[0].detach()
                x2d = x.reshape(-1, x.shape[-1]).to(torch.float64)
                n_tok = x2d.shape[0]
                # Empirical input covariance (1/N) X^T X in float64.
                cov_a = (x2d.T @ x2d) / float(max(n_tok, 1))
                self._last_a[w] = (cov_a, n_tok)

            def _bwd_hook(module: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...], w=weight) -> None:
                if not self.capture_factors or grad_out[0] is None:
                    return
                g = grad_out[0].detach()
                # Loss is mean-reduced over batch B = g.shape[0]; multiply by B to recover
                # exact per-example gradients delta_i = d(l_i)/d(y_i) per Che Eq. (9).
                batch_size = g.shape[0]
                g2d = (g * float(batch_size)).reshape(-1, g.shape[-1]).to(torch.float64)
                n_tok = g2d.shape[0]
                cov_b = (g2d.T @ g2d) / float(max(n_tok, 1))
                self._last_b[w] = (cov_b, n_tok)

            self._handles.append(mod.register_forward_hook(_fwd_hook))
            self._handles.append(mod.register_full_backward_hook(_bwd_hook))

    def remove_hooks(self) -> None:
        """Detach all registered hooks cleanly at the end of training."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def prepare_step(self) -> None:
        """Enable factor capture strictly on `step_count % refresh_k == 0` (Che §3.5)."""
        k = self.param_groups[0]["refresh_k"]
        self.capture_factors = (self.step_count % k) == 0

    @torch.no_grad()
    def step(self, closure=None):
        """Perform one Go-MUON curvature-weighted spectral update step."""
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

        for w in group["params"]:
            if w.grad is None:
                continue
            g = w.grad
            m, n = w.shape
            state = self.state[w]
            if len(state) == 0:
                state["M"] = torch.zeros_like(w)
                state["P_A"] = torch.eye(n, dtype=torch.float32, device=w.device)
                state["P_B"] = torch.eye(m, dtype=torch.float32, device=w.device)
                state["B_bar"] = None

            # Refresh Kronecker inverse-fourth-root coordinate maps on gated steps.
            if refresh_now and w in self._last_a and w in self._last_b:
                cov_a, n_a = self._last_a.pop(w)
                cov_b, n_b = self._last_b.pop(w)
                a_shrunk = oas_shrinkage_fp64(cov_a, n_a)
                b_shrunk = oas_shrinkage_fp64(cov_b, n_b)
                if state["B_bar"] is None:
                    state["B_bar"] = b_shrunk
                else:
                    # Eq. (28): backward EMA on trace-normalized OAS factor.
                    state["B_bar"] = ema_decay * state["B_bar"] + (1.0 - ema_decay) * b_shrunk
                state["P_A"] = inv_fourth_root_spd(a_shrunk, eig_floor=eig_floor)
                state["P_B"] = inv_fourth_root_spd(state["B_bar"], eig_floor=eig_floor)

            # Eq. (30)-(31): momentum & Nesterov source M_hat.
            buf_m = state["M"]
            buf_m.mul_(beta).add_(g, alpha=1.0 - beta)
            m_hat = (1.0 - beta) * g + beta * buf_m

            # Skip grafting if gradient & momentum are identically zero.
            if float(m_hat.abs().max().item()) == 0.0:
                if wd > 0.0:
                    w.mul_(1.0 - lr * wd)
                continue

            p_a = state["P_A"]
            p_b = state["P_B"]
            # Eq. (32): curvature-weighted source C_t = P_B M_hat P_A.
            c_mat = p_b @ m_hat @ p_a
            # Eq. (33): polar factor + mandatory map-back D0 = P_B Polar(C_t) P_A (Theorem 1).
            q_mat = polar_factor(c_mat, method=p_method, steps=p_steps, polar_dtype=p_dtype)
            d0 = p_b @ q_mat @ p_a
            # Eq. (34): Frobenius energy graft to Muon norm sqrt(min(m, n)).
            d0_norm = d0.norm().clamp(min=1e-12)
            d_graft = d0 * (math.sqrt(min(m, n)) / d0_norm)
            # Eq. (35): aspect-ratio scaling sqrt(max(1, m/n)) + decoupled weight decay.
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
        Implements Algorithm 1 of Hubler, Lion, Orvieto, & He (2026, arXiv:2606.23637):
        parameterizes W = Diag(g) U with unit-norm rows U in (S^{n-1})^m, computes
        Riemannian tangent gradient grad_U = Diag(g)(G - Diag(grad_g) U), orthogonalizes
        Nesterov momentum via Polar Express, retracts U onto the oblique manifold with
        explicit schedule kappa_t = (1 + c * max(0, t - t_w))^{-p}, and updates radial
        scales g with Adam (optionally with decoupled radial weight decay wd_g).
    """

    def __init__(
        self,
        params,
        lr: float = 0.04,
        momentum: float = 0.95,
        beta2: float = 0.98,
        weight_decay: float = 0.0,
        angular_c: float = 0.001,
        angular_p: float = 1.0,
        angular_warmup: int = 100,
        polar_method: str = "polar_express",
        polar_steps: int = 5,
        polar_dtype: str = "float32",
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta2=beta2,
            weight_decay=weight_decay,
            angular_c=angular_c,
            angular_p=angular_p,
            angular_warmup=angular_warmup,
            polar_method=polar_method,
            polar_steps=polar_steps,
            polar_dtype=polar_dtype,
        )
        super().__init__(params, defaults)
        self.step_count = 0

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
            beta1 = group["momentum"]
            beta2 = group["beta2"]
            wd = group["weight_decay"]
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
                if len(state) == 0:
                    g_init = w.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    state["g"] = g_init.clone()
                    state["U"] = w / g_init
                    state["M"] = torch.zeros_like(w)
                    state["m_g"] = torch.zeros_like(g_init)
                    state["v_g"] = torch.zeros_like(g_init)
                g_scale = state["g"]
                u = state["U"]
                # Radial gradient diag(G U^T) and Riemannian tangent gradient (Eq. 3).
                grad_g = (grad * u).sum(dim=-1, keepdim=True)
                grad_u = g_scale * (grad - grad_g * u)
                # Ambient momentum + Nesterov orthogonalization.
                buf_m = state["M"]
                buf_m.mul_(beta1).add_(grad_u)
                o_mat = polar_factor(
                    grad_u + beta1 * buf_m,
                    method=group["polar_method"],
                    steps=group["polar_steps"],
                    polar_dtype=group["polar_dtype"],
                )
                # Dimension-independent shape scaling s_{m,n} = sqrt(max(1, m/n)) (§3.4.2).
                s_mn = math.sqrt(max(1.0, float(m) / float(n)))
                u_new = u - (lr * kappa * s_mn) * o_mat
                u = u_new / u_new.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                state["U"] = u
                # Radial scale Adam update (unscaled by kappa_t) with optional decoupled WD on g.
                m_g = state["m_g"]
                v_g = state["v_g"]
                m_g.mul_(beta1).add_(grad_g, alpha=1.0 - beta1)
                v_g.mul_(beta2).addcmul_(grad_g, grad_g, value=1.0 - beta2)
                m_hat = m_g / (1.0 - beta1 ** t)
                v_hat = v_g / (1.0 - beta2 ** t)
                if wd > 0.0:
                    g_scale.mul_(1.0 - lr * wd)
                g_scale.add_(m_hat / (v_hat.sqrt() + 1e-8), alpha=-lr).clamp_(min=1e-6)
                # Recompose W = Diag(g) U.
                w.copy_(g_scale * u)
        return loss


class CautiousAdamW(torch.optim.Optimizer):
    """Cautious AdamW with strictly unscaled decoupled weight decay (Liang et al. 2024/2026).

    Global context:
        Implements Algorithm 1 & 2 of Liang, Chen, Liu, & Liu (arXiv:2411.16085),
        defaulting `scale_wd=False` per Adversarial Review #1 / Literature Review §4.5
        so decoupled weight decay stays exactly `lr * wd` instead of being silently
        inflated by ~1.8x through the active-mask scaling factor.
    """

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
                # Cautious alignment mask phi = I(u * g > 0) with Eq. (1) rescaling d / (nnz + 1).
                mask = (u * g > 0).to(g.dtype)
                scale = float(p.numel()) / (mask.sum() + 1.0)
                if wd > 0.0:
                    wd_lr = lr * scale if scale_wd else lr
                    p.mul_(1.0 - wd_lr * wd)
                p.add_(u * mask, alpha=-lr * float(scale.item()))
        return loss


class CautiousMuon(torch.optim.Optimizer):
    """Cautious Muon with Polar Express and unscaled decoupled weight decay (App. E.3)."""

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
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            polar_method=polar_method,
            polar_steps=polar_steps,
            polar_dtype=polar_dtype,
            spectral_scale=spectral_scale,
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
                # Apply cautious alignment mask with unscaled decoupled weight decay.
                mask = (u * g > 0).to(g.dtype)
                c_scale = float(p.numel()) / (mask.sum() + 1.0)
                aspect = math.sqrt(max(1.0, float(m) / float(n))) if group["spectral_scale"] else 1.0
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(u * mask, alpha=-lr * aspect * float(c_scale.item()))
        return loss


class RandomOrthogonalControlOptimizer(torch.optim.Optimizer):
    """Negative control replacing polar orthogonalization with random semi-orthogonal matrices.

    Global context:
        Verifies that Muon / Go-MUON speedups come from aligned spectral descent rather
        than isotropic noise injection of matched Frobenius norm.
    """

    def __init__(self, params, lr: float = 0.02, weight_decay: float = 0.1) -> None:
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None or p.ndim != 2:
                    continue
                m, n = p.shape
                # Draw random semi-orthogonal matrix Q via reduced QR (matched Frobenius norm).
                rand_mat = torch.randn((max(m, n), min(m, n)), device=p.device, dtype=torch.float32)
                q, _ = torch.linalg.qr(rand_mat, mode="reduced")
                if m < n:
                    q = q.T
                aspect = math.sqrt(max(1.0, float(m) / float(n)))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(q.to(p.dtype), alpha=-lr * aspect)
        return None


class CompositeOptimizer:
    """Unified multi-group optimizer orchestrating pre-step filters, warmup, and RowClip.

    Local explanation:
        Wraps one or two underlying PyTorch optimizers (e.g., matrix optimizer for hidden
        2D weights + auxiliary AdamW for embeddings/readout/1D weights), manages linear LR
        warmup, triggers Go-MUON hook gating, applies optional pre-step transforms
        (`Grokfast-EMA`, `OrthoGrad`, `EGD-RSVD`, `GradNorm`), and executes optional
        post-step per-row L2 clipping (`clip_weight_norms`, `init_norm=None` in Track 1A).
    """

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
        # Store base LRs so linear warmup scales every parameter group cleanly.
        self._base_lrs: list[list[float]] = [
            [float(g["lr"]) for g in opt.param_groups] for opt in optimizers
        ]
        # Track Go-MUON instance if present so hooks are gated & cleaned up properly.
        self.go_muon: Optional[GoMuonOptimizer] = next(
            (o for o in optimizers if isinstance(o, GoMuonOptimizer)), None
        )

    def zero_grad(self) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=True)

    def prepare_step(self) -> None:
        """Gate Go-MUON hooks before forward/backward."""
        if self.go_muon is not None:
            self.go_muon.prepare_step()

    def _apply_warmup(self) -> None:
        w = self.cfg.warmup_steps
        if w <= 0:
            return
        factor = 1.0 if (self.step_idx + 1) >= w else float(self.step_idx + 1) / float(w)
        for opt, base_lrs in zip(self.optimizers, self._base_lrs):
            for group, base_lr in zip(opt.param_groups, base_lrs):
                group["lr"] = base_lr * factor

    def step(self) -> None:
        """Run pre-step transforms, LR warmup, optimizer steps, and optional RowClip."""
        self._apply_warmup()

        # Pre-step gradient transforms (applied strictly before optimizer steps).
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
            # Plain L2 gradient normalization baseline (Zhou et al. 2025 §3.2 missing control).
            with torch.no_grad():
                grads = [p.grad for p in self.model.parameters() if p.grad is not None]
                total_norm = torch.sqrt(sum((g.square().sum() for g in grads), torch.tensor(0.0, device=grads[0].device)))
                if total_norm > 1e-12:
                    scale = self.cfg.gradnorm_c / total_norm
                    for g in grads:
                        g.mul_(scale)

        for opt in self.optimizers:
            opt.step()

        # Post-step per-row L2 weight norm clipping on decoder layers only (`cliptogrok`).
        if self.cfg.row_clip_max_norm is not None and self.cfg.row_clip_max_norm > 0.0:
            clip_weight_norms(self.model, max_norm=self.cfg.row_clip_max_norm)

        self.step_idx += 1

    def cleanup(self) -> None:
        if self.go_muon is not None:
            self.go_muon.remove_hooks()

    def state_dict(self) -> dict[str, Any]:
        return {
            "step_idx": self.step_idx,
            "optimizers": [opt.state_dict() for opt in self.optimizers],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step_idx = int(state["step_idx"])
        for opt, sd in zip(self.optimizers, state["optimizers"]):
            opt.load_state_dict(sd)


def _split_model_parameters(
    model: nn.Module,
    include_embed_head_in_matrix: bool = False,
) -> tuple[list[nn.Linear], list[nn.Parameter], list[nn.Parameter]]:
    """Partition parameters into hidden 2D linear modules/weights vs. auxiliary/interface params."""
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
    return hidden_linears, matrix_params, aux_params if not include_embed_head_in_matrix else [
        p for p in aux_params
    ]


def build_optimizer(model: nn.Module, cfg: OptimizerConfig) -> CompositeOptimizer:
    """Construct the requested optimizer with exact upstream libraries and TF32=off hygiene."""
    hidden_linears, matrix_params, aux_params = _split_model_parameters(
        model, include_embed_head_in_matrix=cfg.apply_spectral_to_embed_head
    )
    interface_names = ("token_embed", "pos_embed", "token_embeddings", "position_embeddings", "unembed", "head")
    interface_params = [
        p for n, p in model.named_parameters() if p.requires_grad and any(t in n for t in interface_names)
    ]

    def _make_aux_adamw(params: list[nn.Parameter]) -> torch.optim.AdamW:
        return torch.optim.AdamW(
            params,
            lr=cfg.aux_lr,
            betas=(cfg.beta1, cfg.beta2),
            weight_decay=cfg.aux_weight_decay,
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
        optimizers.append(
            Lion(
                model.parameters(),
                lr=cfg.lr,
                betas=(cfg.beta1, cfg.beta2),
                weight_decay=cfg.weight_decay,
                decoupled_weight_decay=True,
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
        use_scale = cfg.spectral_scale and (name != "lean5")
        coeff = "polar_express" if cfg.polar_method == "polar_express" else "simple"
        # Use NVIDIA-NeMo/Emerging-Optimizers Muon directly with fp32_matmul_prec='highest'.
        optimizers.append(
            EOMuon(
                matrix_params,
                lr=cfg.lr,
                momentum=cfg.momentum,
                weight_decay=cfg.weight_decay,
                nesterov=cfg.nesterov,
                weight_decay_method="decoupled",
                fp32_matmul_prec="highest",
                coefficient_type=coeff,
                num_ns_steps=cfg.polar_steps,
                scale_mode="spectral" if use_scale else "unit_rms_norm",
                extra_scale_factor=1.0,
            )
        )
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "normuon":
        coeff = "polar_express" if cfg.polar_method == "polar_express" else "simple"
        optimizers.append(
            EOAdaptiveMuon(
                matrix_params,
                lr=cfg.lr,
                momentum=cfg.momentum,
                weight_decay=cfg.weight_decay,
                nesterov=cfg.nesterov,
                weight_decay_method="decoupled",
                fp32_matmul_prec="highest",
                coefficient_type=coeff,
                num_ns_steps=cfg.polar_steps,
                scale_mode="spectral" if cfg.spectral_scale else "unit_rms_norm",
                extra_scale_factor=1.0,
                moment2_method="normuon",
                beta2=0.95,
            )
        )
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "muon_hyperball":
        # Normalize matrix parameters to exact shared Frobenius norm only if hyperball_radius is set;
        # otherwise create per-parameter radius groups preserving identical W_0 in Track 1A!
        coeff = "polar_express" if cfg.polar_method == "polar_express" else "simple"
        for p in matrix_params:
            rad = float(cfg.hyperball_radius) if cfg.hyperball_radius is not None else float(p.detach().norm().item())
            if cfg.hyperball_radius is not None:
                with torch.no_grad():
                    p.mul_(rad / p.norm().clamp(min=1e-12))
            optimizers.append(
                EOMuonHyperball(
                    [p],
                    lr=cfg.lr,
                    momentum=cfg.momentum,
                    weight_decay=0.0,
                    nesterov=cfg.nesterov,
                    fp32_matmul_prec="highest",
                    coefficient_type=coeff,
                    num_ns_steps=cfg.polar_steps,
                    hyperball_radius=rad,
                    extra_scale_factor=1.0,
                )
            )
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "angular_muown":
        optimizers.append(
            AngularMuownOptimizer(
                matrix_params,
                lr=cfg.lr,
                momentum=cfg.momentum,
                beta2=cfg.beta2,
                weight_decay=cfg.weight_decay,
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
            )
        )
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "soap":
        optimizers.append(
            EOSOAP(
                matrix_params,
                lr=cfg.lr,
                betas=(cfg.beta1, cfg.beta2),
                weight_decay=cfg.weight_decay,
                weight_decay_method="decoupled",
                fp32_matmul_prec="highest",
            )
        )
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "scion":
        coeff = "polar_express" if cfg.polar_method == "polar_express" else "simple"
        optimizers.append(
            EOScion(
                matrix_params,
                lr=cfg.lr,
                momentum=cfg.momentum,
                fp32_matmul_prec="highest",
                coefficient_type=coeff,
                num_ns_steps=cfg.polar_steps,
            )
        )
        if aux_params:
            optimizers.append(_make_aux_adamw(aux_params))
    elif name == "random_ortho":
        optimizers.append(
            RandomOrthogonalControlOptimizer(
                matrix_params,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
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
