"""Leverage-Uniform Aurora Polar Factor kernels for NVIDIA Blackwell / PyTorch.

Implements both 2D (`[M, N]`) and contiguous 3D-batched (`[B, M, N]`) polar
orthogonalization using:
  - Fast BF16 Quintic Newton-Schulz-5 (Blackwell Tensor Cores)
  - Exact FP32 CANS-12 (9 Chebyshev-cubic + 3 classic NS polish steps)
  - Zero-row-safe diagonal row preconditioning (Aurora, Dewulf et al., 2026)
"""

from __future__ import annotations

import torch

_CANS12_COEFFS = (
    (5.182503604966906, -5.178098480082684),
    (2.586120737395915, -0.6479542005271643),
    (2.567364126726186, -0.6454968804392178),
    (2.520560084348265, -0.6393528082067044),
    (2.410759275435182, -0.6248683598710716),
    (2.1883348130094173, -0.5952022073798908),
    (1.8595760874873613, -0.5504490972723968),
    (1.589020160467417, -0.5126569802066718),
    (1.5051653981684994, -0.5007377068751799),
    (1.5, -0.5),
    (1.5, -0.5),
    (1.5, -0.5),
)


@torch.no_grad()
def newton_schulz_5_2d(G: torch.Tensor, ns_steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization on 2D [M, N], returning FP32."""
    transposed = G.shape[0] > G.shape[1]
    X = G.t() if transposed else G
    norm = torch.sqrt(torch.sum(X.float() * X.float()) + eps)
    # Use BF16 on CUDA Tensor Cores; stay FP32 on CPU if BF16 matmul is slow
    ns_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = (X.float() / norm).to(ns_dtype)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(ns_steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    out = X.float()
    return out.t() if transposed else out


@torch.no_grad()
def polar_cans12_2d(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Exact FP32 CANS-12 polar factor on 2D [M, N]."""
    transposed = G.shape[0] > G.shape[1]
    X = (G.t() if transposed else G).float()
    norm = torch.sqrt(torch.sum(X * X) + eps)
    X = X / norm
    for a, b in _CANS12_COEFFS:
        A = X @ X.t()
        X = a * X + b * (A @ X)
    return X.t() if transposed else X


@torch.no_grad()
def aurora_polar_2d(
    G: torch.Tensor,
    pp_iterations: int = 2,
    pp_beta: float = 0.5,
    use_cans12: bool = False,
    ns_steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Leverage-Uniform Aurora Polar Factor on 2D [M, N] (zero-row safe)."""
    m, n = G.shape
    polar_fn = (
        (lambda X: polar_cans12_2d(X, eps=eps))
        if use_cans12
        else (lambda X: newton_schulz_5_2d(X, ns_steps=ns_steps, eps=eps))
    )
    if m <= n:
        return polar_fn(G)

    G32 = G.float()
    row_norm = torch.sqrt(torch.sum(G32 * G32, dim=1, keepdim=True))
    active = row_norm > eps
    D = torch.where(active, 1.0 / torch.clamp(row_norm, min=eps), torch.zeros_like(row_norm))

    U = polar_fn(D * G32)
    for _ in range(max(0, pp_iterations - 1)):
        row_sq = torch.sum(U * U, dim=1, keepdim=True)
        n_act = torch.clamp(active.float().sum(), min=1.0)
        target_sq = torch.where(active, row_sq, torch.zeros_like(row_sq)).sum() / n_act
        ratio = target_sq / torch.clamp(row_sq, min=eps * eps)
        D = torch.where(active, D * torch.pow(ratio, pp_beta), torch.zeros_like(D))
        U = polar_fn(D * G32)
    return U


@torch.no_grad()
def _polar_3d_bf16_ns5(G: torch.Tensor, transposed: bool, ns_steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """3D-batched quintic Newton-Schulz on [B, M, N] returning FP32."""
    X = G.transpose(1, 2) if transposed else G
    norm = torch.sqrt(torch.sum(X.float() * X.float(), dim=(1, 2), keepdim=True) + eps)
    ns_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = (X.float() / norm).to(ns_dtype)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(ns_steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B_mat = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B_mat, X)
    out = X.float()
    return out.transpose(1, 2) if transposed else out


@torch.no_grad()
def _polar_3d_fp32_cans12(G: torch.Tensor, transposed: bool, eps: float = 1e-7) -> torch.Tensor:
    """3D-batched exact FP32 CANS-12 polar factor on [B, M, N]."""
    X = (G.transpose(1, 2) if transposed else G).float()
    norm = torch.sqrt(torch.sum(X * X, dim=(1, 2), keepdim=True) + eps)
    X = X / norm
    for a, b in _CANS12_COEFFS:
        A = torch.bmm(X, X.transpose(1, 2))
        X = a * X + b * torch.bmm(A, X)
    return X.transpose(1, 2) if transposed else X


@torch.no_grad()
def aurora_polar_3d(
    G: torch.Tensor,
    pp_iterations: int = 2,
    pp_beta: float = 0.5,
    use_cans12: bool = False,
    ns_steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """3D-batched Leverage-Uniform Aurora Polar Factor on [B, M, N] (zero-row safe)."""
    _, m, n = G.shape
    transposed = m > n
    polar_fn = (
        (lambda X: _polar_3d_fp32_cans12(X, transposed, eps=eps))
        if use_cans12
        else (lambda X: _polar_3d_bf16_ns5(X, transposed, ns_steps=ns_steps, eps=eps))
    )
    if not transposed:
        return polar_fn(G)

    G32 = G.float()
    row_norm = torch.sqrt(torch.sum(G32 * G32, dim=2, keepdim=True))
    active = row_norm > eps
    D = torch.where(active, 1.0 / torch.clamp(row_norm, min=eps), torch.zeros_like(row_norm))

    U = polar_fn(D * G32)
    for _ in range(max(0, pp_iterations - 1)):
        row_sq = torch.sum(U * U, dim=2, keepdim=True)
        n_act = torch.clamp(active.float().sum(dim=1, keepdim=True), min=1.0)
        target_sq = torch.where(active, row_sq, torch.zeros_like(row_sq)).sum(dim=1, keepdim=True) / n_act
        ratio = target_sq / torch.clamp(row_sq, min=eps * eps)
        D = torch.where(active, D * torch.pow(ratio, pp_beta), torch.zeros_like(D))
        U = polar_fn(D * G32)
    return U
