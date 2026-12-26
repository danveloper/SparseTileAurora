"""Leverage-Uniform Aurora Polar Factor kernels for Apple Silicon MLX.

Implements:
  - Fast BF16 Quintic Newton-Schulz-5 (`newton_schulz_5`)
  - Exact FP32 CANS-12 Chebyshev-cubic Polar Factor (`polar_cans12`)
  - Zero-row-safe Leverage-Uniform Aurora Polar Factor (`aurora_polar_2d`),
    solving U = polar(D * G) on the intersection of the Stiefel manifold
    (U^T U = I_N) and the row-oblique manifold (||U_i||_2^2 = const across
    active rows) for tall matrices (M > N).
"""

from __future__ import annotations

import mlx.core as mx


def newton_schulz_5(G: mx.array, ns_dtype: mx.Dtype = mx.bfloat16, eps: float = 1e-7) -> mx.array:
    """5-step quintic Newton-Schulz orthogonalization on a 2D [M, N] matrix."""
    a = mx.array(3.4445, dtype=ns_dtype)
    b = mx.array(-4.7750, dtype=ns_dtype)
    c = mx.array(2.0315, dtype=ns_dtype)

    X = G.astype(mx.float32)
    norm = mx.sqrt(mx.sum(X * X)) + eps
    X = (X / norm).astype(ns_dtype)

    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for _ in range(5):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


# 9 optimal Chebyshev-cubic iterations + 3 classic cubic Newton-Schulz polish steps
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


def polar_cans12(G: mx.array, eps: float = 1e-7) -> mx.array:
    """Exact FP32 CANS-12 polar factor (9 Chebyshev-cubic + 3 classic NS steps)."""
    X = G.astype(mx.float32)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    norm = mx.sqrt(mx.sum(X * X)) + eps
    X = X / norm
    for a, b in _CANS12_COEFFS:
        A = X @ X.T
        X = a * X + b * (A @ X)
    if transposed:
        X = X.T
    return X


def aurora_polar_2d(
    G: mx.array,
    pp_iterations: int = 2,
    pp_beta: float = 0.5,
    use_cans12: bool = False,
    ns_dtype: mx.Dtype = mx.bfloat16,
    eps: float = 1e-7,
) -> mx.array:
    """Leverage-Uniform Aurora Polar Factor on 2D [M, N] (zero-row safe).

    For tall matrices (M > N): iteratively solves diagonal row preconditioner D
    so U = polar(D * G) equalizes row norms across all active rows while keeping
    U^T U = I_N. Zero-gradient rows (e.g. masked rail rows) stay strictly D = 0
    so they never amplify noise or produce NaNs.

    For square/wide matrices (M <= N): reduces cleanly to the standard polar factor.
    """
    m, n = G.shape
    polar_fn = (
        (lambda X: polar_cans12(X, eps=eps))
        if use_cans12
        else (lambda X: newton_schulz_5(X, ns_dtype=ns_dtype, eps=eps).astype(mx.float32))
    )
    if m <= n:
        return polar_fn(G)

    G32 = G.astype(mx.float32)
    row_norm = mx.sqrt(mx.sum(G32 * G32, axis=1, keepdims=True))
    active = row_norm > eps
    D = mx.where(active, 1.0 / mx.maximum(row_norm, eps), mx.array(0.0, dtype=mx.float32))

    U = polar_fn(D * G32)
    for _ in range(max(0, pp_iterations - 1)):
        row_sq = mx.sum(U * U, axis=1, keepdims=True)
        n_act = mx.maximum(mx.sum(active.astype(mx.float32)), mx.array(1.0, dtype=mx.float32))
        target_sq = mx.sum(mx.where(active, row_sq, mx.array(0.0, dtype=mx.float32))) / n_act
        ratio = target_sq / mx.maximum(row_sq, eps * eps)
        D = mx.where(active, D * mx.power(ratio, pp_beta), mx.array(0.0, dtype=mx.float32))
        U = polar_fn(D * G32)
    return U
