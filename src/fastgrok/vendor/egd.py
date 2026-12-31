"""Egalitarian Gradient Descent (EGD) SVD / Randomized SVD gradient whitening.

Global context:
    Source: Ali Saheb Pasand and Elvis Dohmatob (2025/ICLR 2026), "Egalitarian Gradient
    Descent: A Simple Approach to Accelerated Grokking", arXiv:2510.04930.
    Upstream code: https://github.com/asahebpa/Egalitarian-Gradient-Descent/blob/046e066064d538e8e00adf23268df71fb67ffcd3/grokfast-comparison/main_modmult.py
    Local variant. The harness transforms hidden matrices and uses a relative
    singular value cutoff after normalization. The linked upstream script acts on
    feed-forward matrices with an absolute floor.
"""

from typing import Iterable, Optional

import torch


def randomized_svd_torch(
    G: torch.Tensor,
    rank: int = 36,
    n_iter: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute simplified Halko-Martinsson-Tropp randomized SVD on a 2D gradient matrix.

    Local explanation:
        Draws an isotropic Gaussian sketch `Q` of effective rank `min(rank, m, n)`,
        runs `n_iter` subspace power iterations via reduced QR, projects `B = G @ Q`,
        and computes compact SVD of `B`.
    Global context:
        Uses the upstream power iteration. PyTorch returns Vh, so the lifted
        right factor is Vh_hat @ Q.T. The update below only uses U and S.
        https://docs.pytorch.org/docs/stable/generated/torch.linalg.svd.html
    """
    m, n = G.shape
    eff_rank = min(rank, m, n)
    # Random Gaussian subspace probe on same device/dtype as G.
    Q = torch.randn(n, eff_rank, device=G.device, dtype=G.dtype)
    for _ in range(n_iter):
        Q = torch.linalg.qr(G @ Q, mode="reduced")[0]
        Q = torch.linalg.qr(G.T @ Q, mode="reduced")[0]
    B = G @ Q
    U_hat, S, Vh_hat = torch.linalg.svd(B, full_matrices=False)
    U = U_hat
    Vh = Vh_hat @ Q.T
    return U, S, Vh


@torch.no_grad()
def apply_egd_preconditioner(
    params: Iterable[torch.nn.Parameter],
    rank_svd: Optional[int] = 36,
    n_iter: int = 2,
    eps: float = 1e-6,
) -> None:
    """Whiten 2D parameter gradients via EGD `(G G^T)^{-1/2} G = U S^{-1} U^T G`.

    Local explanation:
        Computes a randomized approximation (when `rank_svd` is set) or a compact
        SVD. Only the exact decomposition makes retained singular values one
        in real arithmetic.
    Global context:
        With randomized SVD, U and S come from the sketch. The left inverse
        square root is then applied to the full input gradient. Components
        below the relative threshold are discarded.
    """
    for p in params:
        if p.grad is None or p.grad.ndim != 2:
            continue
        G64 = p.grad.detach().to(torch.float64)
        fnorm = G64.norm()
        if not torch.isfinite(fnorm) or float(fnorm.item()) <= 1e-300:
            continue
        # Scale-normalize G in float64 before SVD/RSVD so tiny post-memorization gradients
        # (1e-8..1e-20) never freeze under an absolute singular-value cutoff (Review #2 C9).
        G = (G64 / fnorm).to(torch.float32)
        if rank_svd is not None:
            U, S, _ = randomized_svd_torch(G, rank=rank_svd, n_iter=n_iter)
        else:
            U, S, _ = torch.linalg.svd(G, full_matrices=False)
        s_thresh = eps * S.max().clamp(min=1e-12)
        S_inv = torch.where(S > s_thresh, 1.0 / S.clamp(min=s_thresh), torch.zeros_like(S))
        G_precond = (U * S_inv.unsqueeze(0)) @ (U.T @ G)
        p.grad.copy_(G_precond.to(p.grad.dtype))
