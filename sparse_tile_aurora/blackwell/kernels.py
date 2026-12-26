"""Fused Blackwell/Hopper Triton kernels & exact PyTorch fallbacks for SparseTileAurora.

Architecture of the fused Blackwell SM100/SM103 Triton kernels (`TILE_SIZE = 64`):
  - One CTA (program) per active 64x64 tile (m_tiles * n_tiles CTAs per matrix).
  - Pass 1 (`_triton_sq4_decode_momentum_kernel`):
      Loads packed uint8 SQ4 tile [64, 32], per-tile bf16 scale, uint16 clock,
      uint8 visits, and compact gradient tile -> decodes SQ4 in registers ->
      computes wrap-safe dt, floored_wall momentum m_raw, and Nesterov lookahead
      g_orth -> writes compact [m_act, n_act] tensors for Polar orthogonalization.
  - Pass 2 (`_triton_sq4_encode_scatter_kernel`):
      Loads active W tile [64, 64] bf16, G_orth [64, 64] fp32, m_raw [64, 64] fp32 ->
      applies lazy wall-clock decoupled WD + RMS-scaled polar step -> performs
      unbiased bit-level Philox stochastic rounding FP32->BF16 in registers ->
      performs branchless SQ4 stochastic bracket quantization + nibble packing ->
      scatters W, M_sq4, S_bf16, last_step, and visits back to HBM in one launch.

On CPU / non-CUDA devices (or when `use_triton=False`), exact vectorized PyTorch
equivalents run transparently with identical mathematical semantics.
"""

from __future__ import annotations

from typing import Tuple

import torch

TILE_SIZE = 64

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


# ==============================================================================
# 1. Vectorized PyTorch Reference Ops (CPU / MPS / CUDA Fallback)
# ==============================================================================

@torch.no_grad()
def sq4_encode_torch(
    x: torch.Tensor,
    reduce_dims: Tuple[int, ...],
    generator: torch.Generator | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unbiased O(1) stochastic bracket quantization into packed 4-bit Signed Quadratic nibbles."""
    xf = x.float()
    max_abs = xf.abs().amax(dim=reduce_dims, keepdim=True)
    scale_bf16_keep = torch.where(
        max_abs > 0.0,
        (max_abs * 1.004).to(torch.bfloat16),
        torch.zeros_like(max_abs, dtype=torch.bfloat16),
    )
    scale_f32 = scale_bf16_keep.float()

    u = torch.clamp(xf / (scale_f32 + 1e-12), -1.0, 1.0)
    z = torch.sign(u) * torch.sqrt(u.abs()) * 7.0
    s_lo = torch.floor(z)
    s_hi = torch.clamp(s_lo + 1.0, max=7.0)
    inv49 = 1.0 / 49.0
    v_lo = torch.sign(s_lo) * (s_lo * s_lo) * inv49
    v_hi = torch.sign(s_hi) * (s_hi * s_hi) * inv49
    prob_hi = torch.clamp((u - v_lo) / torch.clamp(v_hi - v_lo, min=1e-8), 0.0, 1.0)

    rand_u = torch.rand(xf.shape, device=xf.device, dtype=torch.float32, generator=generator)
    s_quant = torch.where(rand_u < prob_hi, s_hi, s_lo)
    q = torch.clamp(torch.round(s_quant + 7.0), 0.0, 14.0).to(torch.uint8)

    packed = (q[..., 0::2] << 4) | (q[..., 1::2] & 0x0F)
    scale_out = scale_bf16_keep
    pos_dims = sorted((d if d >= 0 else xf.ndim + d) for d in reduce_dims)
    for dim in reversed(pos_dims):
        scale_out = scale_out.squeeze(dim)
    return packed.contiguous(), scale_out.contiguous()


@torch.no_grad()
def sq4_decode_torch(
    packed: torch.Tensor,
    scale_bf16: torch.Tensor,
    expand_dims: Tuple[int, ...],
) -> torch.Tensor:
    """Decode packed SQ4 uint8 nibbles + per-tile bf16 scale back to FP32."""
    q_hi = (packed >> 4) & 0x0F
    q_lo = packed & 0x0F
    q_full = torch.stack([q_hi, q_lo], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    s = q_full.float() - 7.0
    scale_f32 = scale_bf16.float()
    ndim_out = scale_f32.ndim + len(expand_dims)
    pos_dims = sorted(d if d >= 0 else ndim_out + d for d in expand_dims)
    for d in pos_dims:
        scale_f32 = scale_f32.unsqueeze(d)
    return scale_f32 * torch.sign(s) * (s * s) * (1.0 / 49.0)


@torch.no_grad()
def stochastic_round_bf16_torch(
    x_fp32: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Unbiased bit-level stochastic rounding FP32 -> BF16 (zero FP32 master copy needed)."""
    xf = x_fp32.float().contiguous()
    bits = xf.view(torch.int32)
    rand16 = torch.randint(0, 65536, bits.shape, device=bits.device, dtype=torch.int32, generator=generator)
    exp_mask = 0x7F800000
    is_finite = (bits & exp_mask) != exp_mask
    # Adding positive 16-bit integer to IEEE-754 float32 bits carries cleanly into the BF16 mantissa
    rounded = torch.where(is_finite, bits + rand16, bits)
    bf16_u16 = ((rounded >> 16) & 0xFFFF).to(torch.uint16)
    return bf16_u16.view(torch.bfloat16)


# ==============================================================================
# 2. Custom Triton Blackwell (SM100/SM103) Fused 64x64 Tile Kernels
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _triton_sq4_decode_momentum_kernel(
        M_sq4_ptr,          # [T_in, T_out, 64, 32] uint8
        S_bf16_ptr,         # [T_in, T_out] bf16
        last_step_ptr,      # [T_in, T_out] int32 (stored wrap-safe 0..65535)
        visits_ptr,         # [T_in, T_out] uint8
        idx_in_ptr,         # [m_tiles] int32
        idx_out_ptr,        # [n_tiles] int32
        dW_full_ptr,        # [M, N] fp32/bf16 (contiguous 2D grad)
        m_raw_out_ptr,      # [m_tiles, n_tiles, 64, 64] fp32
        g_orth_out_ptr,     # [m_tiles*64, n_tiles*64] fp32 (compact 2D ready for polar!)
        dt_out_ptr,         # [m_tiles, n_tiles] fp32
        v_new_out_ptr,      # [m_tiles, n_tiles] uint8
        T_out: tl.constexpr,
        N_full: tl.constexpr,
        n_tiles: tl.constexpr,
        step_mod,           # int32 (step & 0xFFFF)
        beta,               # float32
        tau_drift,          # float32
    ):
        pid = tl.program_id(0)
        bi = pid // n_tiles
        bj = pid % n_tiles

        ti = tl.load(idx_in_ptr + bi)
        tj = tl.load(idx_out_ptr + bj)
        tile_linear = ti * T_out + tj

        # Per-tile metadata
        scale_f32 = tl.load(S_bf16_ptr + tile_linear).to(tl.float32)
        ls = tl.load(last_step_ptr + tile_linear).to(tl.int32)
        v_old = tl.load(visits_ptr + tile_linear).to(tl.int32)

        diff = (step_mod - ls) & 0xFFFF
        dt = tl.maximum(1, diff).to(tl.float32)
        v_new = tl.minimum(255, v_old + 1)
        v_old_f = v_old.to(tl.float32)
        v_new_f = v_new.to(tl.float32)

        # Floored-wall logical-visit momentum coefficients
        drift = tl.exp(-tl.maximum(0.0, dt - 1.0) / tau_drift)
        # pow(beta, dt) = exp(dt * log(beta))
        log_b = tl.log(beta)
        raw_decay = tl.maximum(0.50 * drift, tl.exp(dt * log_b))
        eff_beta = tl.where(v_old > 0, raw_decay, 0.0)

        bc_old = 1.0 - tl.exp(v_old_f * log_b)
        bc_new = 1.0 - tl.exp(v_new_f * log_b)
        w_old = eff_beta
        w_new = bc_new - eff_beta * bc_old
        bc_nest = 1.0 - tl.exp((v_new_f + 1.0) * log_b)

        tl.store(dt_out_ptr + pid, dt)
        tl.store(v_new_out_ptr + pid, v_new.to(tl.uint8))

        # Decode 64x32 uint8 nibbles -> even (hi) & odd (lo) 64x32 halves
        offs_r = tl.arange(0, 64)
        offs_p = tl.arange(0, 32)
        sq4_base = M_sq4_ptr + tile_linear * (64 * 32)
        packed = tl.load(sq4_base + offs_r[:, None] * 32 + offs_p[None, :]).to(tl.int32)

        q_hi = (packed >> 4) & 0x0F
        q_lo = packed & 0x0F
        s_hi = q_hi.to(tl.float32) - 7.0
        s_lo = q_lo.to(tl.float32) - 7.0
        inv49 = 1.0 / 49.0
        m_prev_hi = scale_f32 * tl.where(s_hi >= 0.0, 1.0, -1.0) * (s_hi * s_hi) * inv49
        m_prev_lo = scale_f32 * tl.where(s_lo >= 0.0, 1.0, -1.0) * (s_lo * s_lo) * inv49

        # Load even & odd columns of active 64x64 gradient tile directly from full 2D dW
        g_row = ti * 64 + offs_r[:, None]
        g_col_hi = tj * 64 + offs_p[None, :] * 2
        g_col_lo = g_col_hi + 1
        dW_hi = tl.load(dW_full_ptr + g_row * N_full + g_col_hi).to(tl.float32)
        dW_lo = tl.load(dW_full_ptr + g_row * N_full + g_col_lo).to(tl.float32)

        m_raw_hi = w_old * m_prev_hi + w_new * dW_hi
        m_raw_lo = w_old * m_prev_lo + w_new * dW_lo

        om_b = 1.0 - beta
        g_orth_hi = (beta * m_raw_hi + om_b * dW_hi) / bc_nest
        g_orth_lo = (beta * m_raw_lo + om_b * dW_lo) / bc_nest

        # Store m_raw [m_tiles, n_tiles, 64, 64]
        mr_base = m_raw_out_ptr + pid * (64 * 64)
        tl.store(mr_base + offs_r[:, None] * 64 + offs_p[None, :] * 2, m_raw_hi)
        tl.store(mr_base + offs_r[:, None] * 64 + offs_p[None, :] * 2 + 1, m_raw_lo)

        # Store compact g_orth [m_tiles*64, n_tiles*64] directly in 2D layout for polar!
        n_act = n_tiles * 64
        out_r = bi * 64 + offs_r[:, None]
        out_c_hi = bj * 64 + offs_p[None, :] * 2
        tl.store(g_orth_out_ptr + out_r * n_act + out_c_hi, g_orth_hi)
        tl.store(g_orth_out_ptr + out_r * n_act + out_c_hi + 1, g_orth_lo)


    @triton.jit
    def _triton_sq4_encode_scatter_kernel(
        W_full_ptr,         # [M, N] bf16 (updated in-place on active tiles!)
        M_sq4_ptr,          # [T_in, T_out, 64, 32] uint8
        S_bf16_ptr,         # [T_in, T_out] bf16
        last_step_ptr,      # [T_in, T_out] int32
        visits_ptr,         # [T_in, T_out] uint8
        idx_in_ptr,         # [m_tiles] int32
        idx_out_ptr,        # [n_tiles] int32
        m_raw_ptr,          # [m_tiles, n_tiles, 64, 64] fp32
        G_orth_ptr,         # [m_tiles*64, n_tiles*64] fp32
        dt_ptr,             # [m_tiles, n_tiles] fp32
        v_new_ptr,          # [m_tiles, n_tiles] uint8
        T_out: tl.constexpr,
        N_full: tl.constexpr,
        n_tiles: tl.constexpr,
        step_mod,           # int32
        lr,                 # float32
        wd,                 # float32
        rms_scale,          # float32 (lr * 0.2 / cur_rms)
        seed_w,             # int32 Philox seed for BF16 stochastic rounding
        seed_q,             # int32 Philox seed for SQ4 stochastic rounding
    ):
        pid = tl.program_id(0)
        bi = pid // n_tiles
        bj = pid % n_tiles

        ti = tl.load(idx_in_ptr + bi)
        tj = tl.load(idx_out_ptr + bj)
        tile_linear = ti * T_out + tj

        dt = tl.load(dt_ptr + pid)
        v_new = tl.load(v_new_ptr + pid)

        offs_r = tl.arange(0, 64)
        offs_p = tl.arange(0, 32)
        mr_base = m_raw_ptr + pid * (64 * 64)
        m_hi = tl.load(mr_base + offs_r[:, None] * 64 + offs_p[None, :] * 2)
        m_lo = tl.load(mr_base + offs_r[:, None] * 64 + offs_p[None, :] * 2 + 1)

        # Load orthogonal update [64, 64] from compact G_orth
        n_act = n_tiles * 64
        in_r = bi * 64 + offs_r[:, None]
        in_c_hi = bj * 64 + offs_p[None, :] * 2
        g_hi = tl.load(G_orth_ptr + in_r * n_act + in_c_hi)
        g_lo = tl.load(G_orth_ptr + in_r * n_act + in_c_hi + 1)

        # Load current BF16 weights for active tile
        w_r = ti * 64 + offs_r[:, None]
        w_c_hi = tj * 64 + offs_p[None, :] * 2
        w_c_lo = w_c_hi + 1
        w_hi = tl.load(W_full_ptr + w_r * N_full + w_c_hi).to(tl.float32)
        w_lo = tl.load(W_full_ptr + w_r * N_full + w_c_lo).to(tl.float32)

        # Lazy wall-clock decoupled WD + polar update
        decay_w = tl.exp(dt * tl.log(tl.maximum(1e-6, 1.0 - lr * wd)))
        wn_hi = decay_w * w_hi - rms_scale * g_hi
        wn_lo = decay_w * w_lo - rms_scale * g_lo

        # Unbiased bit-level Philox stochastic rounding FP32 -> BF16
        elem_idx_hi = pid * 4096 + offs_r[:, None] * 64 + offs_p[None, :] * 2
        elem_idx_lo = elem_idx_hi + 1
        rw_hi = (tl.randint(seed_w, elem_idx_hi) & 0xFFFF).to(tl.uint32)
        rw_lo = (tl.randint(seed_w, elem_idx_lo) & 0xFFFF).to(tl.uint32)

        b_hi = wn_hi.to(tl.uint32, bitcast=True)
        b_lo = wn_lo.to(tl.uint32, bitcast=True)
        fin_hi = (b_hi & 0x7F800000) != 0x7F800000
        fin_lo = (b_lo & 0x7F800000) != 0x7F800000
        r_hi = tl.where(fin_hi, b_hi + rw_hi, b_hi)
        r_lo = tl.where(fin_lo, b_lo + rw_lo, b_lo)
        out_w_hi = ((r_hi >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        out_w_lo = ((r_lo >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)

        tl.store(W_full_ptr + w_r * N_full + w_c_hi, out_w_hi)
        tl.store(W_full_ptr + w_r * N_full + w_c_lo, out_w_lo)

        # Per-tile SQ4 stochastic bracket quantization + uint8 nibble pack
        max_a = tl.maximum(tl.max(tl.abs(m_hi)), tl.max(tl.abs(m_lo)))
        scale_bf16 = tl.where(max_a > 0.0, (max_a * 1.004).to(tl.bfloat16), tl.zeros((), dtype=tl.bfloat16))
        scale_f32 = scale_bf16.to(tl.float32)

        inv_s = 1.0 / (scale_f32 + 1e-12)
        inv49 = 1.0 / 49.0

        u_hi = tl.minimum(1.0, tl.maximum(-1.0, m_hi * inv_s))
        z_hi = tl.where(u_hi >= 0.0, 1.0, -1.0) * tl.sqrt(tl.abs(u_hi)) * 7.0
        slo_hi = tl.floor(z_hi)
        shi_hi = tl.minimum(7.0, slo_hi + 1.0)
        vlo_hi = tl.where(slo_hi >= 0.0, 1.0, -1.0) * (slo_hi * slo_hi) * inv49
        vhi_hi = tl.where(shi_hi >= 0.0, 1.0, -1.0) * (shi_hi * shi_hi) * inv49
        phi_hi = tl.minimum(1.0, tl.maximum(0.0, (u_hi - vlo_hi) / tl.maximum(vhi_hi - vlo_hi, 1e-8)))
        rq_hi = tl.rand(seed_q, elem_idx_hi)
        sq_hi = tl.where(rq_hi < phi_hi, shi_hi, slo_hi)
        q_hi = tl.minimum(14.0, tl.maximum(0.0, tl.floor(sq_hi + 7.5))).to(tl.uint8)

        u_lo = tl.minimum(1.0, tl.maximum(-1.0, m_lo * inv_s))
        z_lo = tl.where(u_lo >= 0.0, 1.0, -1.0) * tl.sqrt(tl.abs(u_lo)) * 7.0
        slo_lo = tl.floor(z_lo)
        shi_lo = tl.minimum(7.0, slo_lo + 1.0)
        vlo_lo = tl.where(slo_lo >= 0.0, 1.0, -1.0) * (slo_lo * slo_lo) * inv49
        vhi_lo = tl.where(shi_lo >= 0.0, 1.0, -1.0) * (shi_lo * shi_lo) * inv49
        phi_lo = tl.minimum(1.0, tl.maximum(0.0, (u_lo - vlo_lo) / tl.maximum(vhi_lo - vlo_lo, 1e-8)))
        rq_lo = tl.rand(seed_q, elem_idx_lo)
        sq_lo = tl.where(rq_lo < phi_lo, shi_lo, slo_lo)
        q_lo = tl.minimum(14.0, tl.maximum(0.0, tl.floor(sq_lo + 7.5))).to(tl.uint8)

        packed = (q_hi << 4) | (q_lo & 0x0F)
        sq4_base = M_sq4_ptr + tile_linear * (64 * 32)
        tl.store(sq4_base + offs_r[:, None] * 32 + offs_p[None, :], packed)
        tl.store(S_bf16_ptr + tile_linear, scale_bf16)
        tl.store(last_step_ptr + tile_linear, step_mod)
        tl.store(visits_ptr + tile_linear, v_new)


# ==============================================================================
# 3. Unified Dispatch: Triton Blackwell Fast Path vs. PyTorch Reference
# ==============================================================================

@torch.no_grad()
def sparse_tile_sq4_decode_momentum(
    M_sq4: torch.Tensor,
    S_bf16: torch.Tensor,
    last_step: torch.Tensor,
    visits: torch.Tensor,
    idx_in: torch.Tensor,
    idx_out: torch.Tensor,
    dW_full: torch.Tensor,
    step_mod: int,
    beta: float,
    tau_drift: float,
    use_triton: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode SQ4 momentum for active tiles and compute floored_wall + Nesterov lookahead."""
    m_tiles = int(idx_in.numel())
    n_tiles = int(idx_out.numel())
    T_in, T_out = int(S_bf16.shape[0]), int(S_bf16.shape[1])
    N_full = T_out * TILE_SIZE
    dev = M_sq4.device

    if use_triton and HAS_TRITON and dev.type == "cuda":
        m_raw = torch.empty((m_tiles, n_tiles, TILE_SIZE, TILE_SIZE), device=dev, dtype=torch.float32)
        g_orth = torch.empty((m_tiles * TILE_SIZE, n_tiles * TILE_SIZE), device=dev, dtype=torch.float32)
        dt = torch.empty((m_tiles, n_tiles), device=dev, dtype=torch.float32)
        v_new = torch.empty((m_tiles, n_tiles), device=dev, dtype=torch.uint8)
        grid = (m_tiles * n_tiles,)
        _triton_sq4_decode_momentum_kernel[grid](
            M_sq4, S_bf16, last_step, visits, idx_in, idx_out, dW_full.contiguous(),
            m_raw, g_orth, dt, v_new,
            T_out=T_out, N_full=N_full, n_tiles=n_tiles,
            step_mod=int(step_mod), beta=float(beta), tau_drift=float(tau_drift),
            num_warps=4,
        )
        return m_raw, g_orth, dt, v_new

    # Exact PyTorch vectorized reference path
    r = idx_in[:, None]
    c = idx_out[None, :]
    diff = (int(step_mod) - last_step[r, c].to(torch.int32)) & 0xFFFF
    dt = torch.clamp(diff, min=1).float()

    v_old_i32 = visits[r, c].to(torch.int32)
    v_old_f = v_old_i32.float()
    v_new_i32 = torch.clamp(v_old_i32 + 1, max=255)
    v_new_f = v_new_i32.float()

    drift = torch.exp(-torch.clamp(dt - 1.0, min=0.0) / float(tau_drift))
    raw_decay = torch.maximum(0.50 * drift, torch.pow(torch.tensor(beta, device=dev, dtype=torch.float32), dt))
    eff_beta = torch.where(v_old_i32 > 0, raw_decay, torch.zeros_like(raw_decay))

    bc_old = 1.0 - torch.pow(torch.tensor(beta, device=dev, dtype=torch.float32), v_old_f)
    bc_new = 1.0 - torch.pow(torch.tensor(beta, device=dev, dtype=torch.float32), v_new_f)
    w_old = eff_beta.unsqueeze(-1).unsqueeze(-1)
    w_new = (bc_new - eff_beta * bc_old).unsqueeze(-1).unsqueeze(-1)

    m_prev = sq4_decode_torch(M_sq4[r, c], S_bf16[r, c], expand_dims=(2, 3))
    dW_tiled = dW_full.float().reshape(T_in, TILE_SIZE, T_out, TILE_SIZE).permute(0, 2, 1, 3)
    dW_act = dW_tiled[r, c]
    m_raw = w_old * m_prev + w_new * dW_act

    bc_nest = (1.0 - torch.pow(torch.tensor(beta, device=dev, dtype=torch.float32), v_new_f + 1.0)).unsqueeze(-1).unsqueeze(-1)
    g_orth_tiles = (beta * m_raw + (1.0 - beta) * dW_act) / bc_nest
    g_orth = g_orth_tiles.permute(0, 2, 1, 3).reshape(m_tiles * TILE_SIZE, n_tiles * TILE_SIZE).contiguous()
    return m_raw, g_orth, dt, v_new_i32.to(torch.uint8)


@torch.no_grad()
def sparse_tile_sq4_encode_scatter(
    W_full: torch.Tensor,
    M_sq4: torch.Tensor,
    S_bf16: torch.Tensor,
    last_step: torch.Tensor,
    visits: torch.Tensor,
    idx_in: torch.Tensor,
    idx_out: torch.Tensor,
    m_raw: torch.Tensor,
    G_orth: torch.Tensor,
    dt: torch.Tensor,
    v_new: torch.Tensor,
    step_mod: int,
    lr: float,
    wd: float,
    rms_scale: float,
    seed_w: int,
    seed_q: int,
    use_triton: bool = True,
) -> None:
    """Apply lazy WD + orthogonal update with unbiased BF16 rounding and re-encode SQ4 state in-place."""
    m_tiles = int(idx_in.numel())
    n_tiles = int(idx_out.numel())
    T_in, T_out = int(S_bf16.shape[0]), int(S_bf16.shape[1])
    N_full = T_out * TILE_SIZE
    dev = W_full.device

    if use_triton and HAS_TRITON and dev.type == "cuda" and W_full.dtype == torch.bfloat16 and W_full.is_contiguous():
        grid = (m_tiles * n_tiles,)
        _triton_sq4_encode_scatter_kernel[grid](
            W_full, M_sq4, S_bf16, last_step, visits, idx_in, idx_out,
            m_raw.contiguous(), G_orth.contiguous(), dt.contiguous(), v_new.contiguous(),
            T_out=T_out, N_full=N_full, n_tiles=n_tiles,
            step_mod=int(step_mod), lr=float(lr), wd=float(wd), rms_scale=float(rms_scale),
            seed_w=int(seed_w), seed_q=int(seed_q),
            num_warps=4,
        )
        return

    # Exact PyTorch vectorized reference path
    r = idx_in[:, None]
    c = idx_out[None, :]
    W_tiled = W_full.reshape(T_in, TILE_SIZE, T_out, TILE_SIZE).permute(0, 2, 1, 3).contiguous()
    G_tiles = G_orth.float().reshape(m_tiles, TILE_SIZE, n_tiles, TILE_SIZE).permute(0, 2, 1, 3)

    decay_w = torch.pow(torch.tensor(max(1e-6, 1.0 - lr * wd), device=dev, dtype=torch.float32), dt).unsqueeze(-1).unsqueeze(-1)
    w_new_f32 = decay_w * W_tiled[r, c].float() - float(rms_scale) * G_tiles

    gen_w = torch.Generator(device=dev).manual_seed(int(seed_w) & 0x7FFFFFFF)
    gen_q = torch.Generator(device=dev).manual_seed(int(seed_q) & 0x7FFFFFFF)
    w_new = stochastic_round_bf16_torch(w_new_f32, generator=gen_w) if W_full.dtype == torch.bfloat16 else w_new_f32.to(W_full.dtype)

    m_packed, s_new = sq4_encode_torch(m_raw, reduce_dims=(2, 3), generator=gen_q)

    W_tiled[r, c] = w_new
    W_full.copy_(W_tiled.permute(0, 2, 1, 3).reshape(T_in * TILE_SIZE, T_out * TILE_SIZE))
    M_sq4[r, c] = m_packed
    S_bf16[r, c] = s_new
    last_step[r, c] = int(step_mod)
    visits[r, c] = v_new
