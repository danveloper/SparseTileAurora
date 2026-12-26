"""SQ4 momentum quantization, stochastic BF16 rounding, and tiled MLX update kernels.

Persistent 2D body memory footprint = 2.501 Bytes / parameter:
  - 2.000 B/param: BF16 weights updated with unbiased bit-level stochastic rounding
  - 0.500 B/param: Branchless 4-bit Signed Quadratic (SQ4) nibble-packed momentum
  - 0.0012 B/param: Per-64x64-tile metadata (bf16 scale + uint16 clock + uint8 visits)
"""

from __future__ import annotations

from typing import Tuple

import mlx.core as mx

from sparse_tile_aurora.mlx.polar import aurora_polar_2d, newton_schulz_5

TILE_SIZE = 64


def sq4_encode(x: mx.array, rng_key: mx.array, reduce_axes: Tuple[int, ...]) -> Tuple[mx.array, mx.array]:
    """Unbiased O(1) stochastic bracket quantization into packed 4-bit Signed Quadratic nibbles."""
    xf = x.astype(mx.float32) if x.dtype != mx.float32 else x
    max_abs = mx.max(mx.abs(xf), axis=reduce_axes, keepdims=True)
    scale_bf16_keep = mx.where(
        max_abs > 0.0,
        (max_abs * 1.004).astype(mx.bfloat16),
        mx.array(0.0, dtype=mx.bfloat16),
    )
    scale_f32 = scale_bf16_keep.astype(mx.float32)

    u = mx.clip(xf / (scale_f32 + 1e-12), -1.0, 1.0)
    z = mx.sign(u) * mx.sqrt(mx.abs(u)) * 7.0
    s_lo = mx.floor(z)
    s_hi = mx.minimum(mx.array(7.0, dtype=mx.float32), s_lo + 1.0)
    inv49 = mx.array(1.0 / 49.0, dtype=mx.float32)
    v_lo = mx.sign(s_lo) * (s_lo * s_lo) * inv49
    v_hi = mx.sign(s_hi) * (s_hi * s_hi) * inv49
    prob_hi = mx.clip((u - v_lo) / mx.maximum(v_hi - v_lo, 1e-8), 0.0, 1.0)

    rand_u = mx.random.uniform(shape=xf.shape, dtype=mx.float32, key=rng_key)
    s_quant = mx.where(rand_u < prob_hi, s_hi, s_lo)
    q = mx.clip(mx.round(s_quant + 7.0), 0.0, 14.0).astype(mx.uint8)

    packed = (q[..., 0::2] << mx.array(4, dtype=mx.uint8)) | (q[..., 1::2] & mx.array(0x0F, dtype=mx.uint8))
    return packed, mx.squeeze(scale_bf16_keep, axis=reduce_axes)


def sq4_decode(packed: mx.array, scale_bf16: mx.array, expand_axes: Tuple[int, ...]) -> mx.array:
    """Decode packed SQ4 uint8 nibbles + per-tile bf16 scale back to FP32."""
    q_hi = (packed >> mx.array(4, dtype=mx.uint8)) & mx.array(0x0F, dtype=mx.uint8)
    q_lo = packed & mx.array(0x0F, dtype=mx.uint8)
    q_full = mx.stack([q_hi, q_lo], axis=-1).reshape(packed.shape[:-1] + (packed.shape[-1] * 2,))
    s = q_full.astype(mx.float32) - 7.0
    scale_f32 = scale_bf16.astype(mx.float32)
    ndim_out = scale_f32.ndim + len(expand_axes)
    pos_axes = sorted(ax if ax >= 0 else ndim_out + ax for ax in expand_axes)
    for ax in pos_axes:
        scale_f32 = mx.expand_dims(scale_f32, axis=ax)
    return scale_f32 * mx.sign(s) * (s * s) * mx.array(1.0 / 49.0, dtype=mx.float32)


def stochastic_round_bf16(x_fp32: mx.array, key: mx.array) -> mx.array:
    """Unbiased bit-level stochastic rounding FP32 -> BF16 (eliminates FP32 master copies)."""
    if x_fp32.dtype != mx.float32:
        x_fp32 = x_fp32.astype(mx.float32)
    bits = x_fp32.view(mx.uint32)
    rand16 = mx.random.randint(0, 65536, shape=bits.shape, dtype=mx.uint32, key=key)
    exp_mask = mx.array(0x7F800000, dtype=mx.uint32)
    is_finite = (bits & exp_mask) != exp_mask
    rounded = mx.where(is_finite, bits + rand16, bits)
    return (rounded >> mx.array(16, dtype=mx.uint32)).astype(mx.uint16).view(mx.bfloat16)


def sparse_tile_aurora_sq4_kernel(
    W_tiled: mx.array,      # [T_in, T_out, 64, 64] bf16
    M_sq4: mx.array,        # [T_in, T_out, 64, 32] uint8
    S_bf16: mx.array,       # [T_in, T_out] bf16
    last_step: mx.array,    # [T_in, T_out] uint16
    visits: mx.array,       # [T_in, T_out] uint8
    idx_in: mx.array,       # [m_tiles] int32
    idx_out: mx.array,      # [n_tiles] int32
    dW_compact: mx.array,   # [m_tiles*64, n_tiles*64] fp32/bf16
    step_arr: mx.array,     # scalar int32 (step & 0xFFFF)
    lr_arr: mx.array,
    beta_arr: mx.array,
    wd_arr: mx.array,
    tau_drift_arr: mx.array,
    rng_key: mx.array,
    use_aurora: bool = True,
    pp_iterations: int = 2,
    pp_beta: float = 0.5,
    use_cans12: bool = False,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Compiled sparse 64x64 tiled Aurora/Muon kernel with floored_wall momentum & SQ4 state."""
    r = idx_in[:, None]
    c = idx_out[None, :]
    m_tiles = idx_in.shape[0]
    n_tiles = idx_out.shape[0]
    m_act = m_tiles * TILE_SIZE
    n_act = n_tiles * TILE_SIZE

    key_w, key_q = mx.random.split(rng_key)

    # Wrap-safe uint16 wall-clock delta_t
    diff = (step_arr - last_step[r, c].astype(mx.int32)) & mx.array(0xFFFF, dtype=mx.int32)
    dt = mx.maximum(mx.array(1, dtype=mx.int32), diff).astype(mx.float32)

    # Floored-wall logical-visit momentum (eliminates sparse-step momentum wipeout)
    v_old_i32 = visits[r, c].astype(mx.int32)
    v_old_f = v_old_i32.astype(mx.float32)
    v_new_i32 = mx.minimum(mx.array(255, dtype=mx.int32), v_old_i32 + 1)
    v_new_f = v_new_i32.astype(mx.float32)

    drift = mx.exp(-mx.maximum(mx.array(0.0, dtype=mx.float32), dt - 1.0) / tau_drift_arr)
    raw_decay = mx.maximum(mx.array(0.50, dtype=mx.float32) * drift, mx.power(beta_arr, dt))
    eff_beta = mx.where(v_old_i32 > 0, raw_decay, mx.array(0.0, dtype=mx.float32))

    bc_old = 1.0 - mx.power(beta_arr, v_old_f)
    bc_new = 1.0 - mx.power(beta_arr, v_new_f)
    w_old = eff_beta[..., None, None]
    w_new = (bc_new - eff_beta * bc_old)[..., None, None]

    m_prev = sq4_decode(M_sq4[r, c], S_bf16[r, c], expand_axes=(2, 3))
    dW_tiles = (
        dW_compact.astype(mx.float32)
        .reshape(m_tiles, TILE_SIZE, n_tiles, TILE_SIZE)
        .transpose(0, 2, 1, 3)
    )
    m_raw = w_old * m_prev + w_new * dW_tiles

    # Nesterov lookahead with exact visit bias-normalization
    one_minus_beta = 1.0 - beta_arr
    bc_nest = (1.0 - mx.power(beta_arr, v_new_f + 1.0))[..., None, None]
    g_orth = (beta_arr * m_raw + one_minus_beta * dW_tiles) / bc_nest

    # Compacted orthogonalization on [m_act, n_act] (64x fewer FLOPs at k=0.25)
    G_2d = g_orth.transpose(0, 2, 1, 3).reshape(m_act, n_act)
    if use_aurora:
        G_orth = aurora_polar_2d(G_2d, pp_iterations=pp_iterations, pp_beta=pp_beta, use_cans12=use_cans12)
    else:
        G_orth = newton_schulz_5(G_2d, ns_dtype=mx.bfloat16)
    G_tiles = (
        G_orth.reshape(m_tiles, TILE_SIZE, n_tiles, TILE_SIZE)
        .transpose(0, 2, 1, 3)
        .astype(mx.float32)
    )

    # RMS-matched gain lock (0.2 * lr RMS update across BF16 NS-5 & FP32 CANS-12)
    cur_rms = mx.sqrt(mx.mean(G_tiles * G_tiles) + 1e-12)
    rms_scale = lr_arr * (mx.array(0.2, dtype=mx.float32) / mx.maximum(cur_rms, mx.array(1e-6, dtype=mx.float32)))
    decay_w = mx.power(1.0 - lr_arr * wd_arr, dt)[..., None, None]
    w_new_f32 = decay_w * W_tiled[r, c].astype(mx.float32) - rms_scale * G_tiles
    w_new = (
        stochastic_round_bf16(w_new_f32, key=key_w)
        if W_tiled.dtype == mx.bfloat16
        else w_new_f32.astype(W_tiled.dtype)
    )

    m_packed, new_scale = sq4_encode(m_raw, rng_key=key_q, reduce_axes=(2, 3))

    W_tiled[r, c] = w_new
    M_sq4[r, c] = m_packed
    S_bf16[r, c] = new_scale
    last_step[r, c] = step_arr.astype(mx.uint16)
    visits[r, c] = v_new_i32.astype(mx.uint8)
    return W_tiled, M_sq4, S_bf16, last_step, visits


def dense_aurora_sq4_kernel(
    W_2d: mx.array,
    M_sq4: mx.array,
    S_bf16: mx.array,
    dW_2d: mx.array,
    lr_arr: mx.array,
    beta_arr: mx.array,
    wd_arr: mx.array,
    rng_key: mx.array,
    use_aurora: bool = True,
    pp_iterations: int = 2,
    pp_beta: float = 0.5,
    use_cans12: bool = False,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Dense k=1.0 SQ4 Aurora/Muon kernel."""
    d_in, d_out = W_2d.shape
    t_in, t_out = d_in // TILE_SIZE, d_out // TILE_SIZE
    key_w, key_q = mx.random.split(rng_key)

    m_prev = sq4_decode(M_sq4, S_bf16, expand_axes=(2, 3)).transpose(0, 2, 1, 3).reshape(d_in, d_out)
    g = dW_2d.astype(mx.float32)
    om = 1.0 - beta_arr
    m_new = beta_arr * m_prev + om * g
    g_orth = beta_arr * m_new + om * g

    if use_aurora:
        G_orth = aurora_polar_2d(
            g_orth, pp_iterations=pp_iterations, pp_beta=pp_beta, use_cans12=use_cans12
        ).astype(mx.float32)
    else:
        G_orth = newton_schulz_5(g_orth, ns_dtype=mx.bfloat16).astype(mx.float32)

    cur_rms = mx.sqrt(mx.mean(G_orth * G_orth) + 1e-12)
    rms_scale = lr_arr * (mx.array(0.2, dtype=mx.float32) / mx.maximum(cur_rms, mx.array(1e-6, dtype=mx.float32)))
    w_new_f32 = (1.0 - lr_arr * wd_arr) * W_2d.astype(mx.float32) - rms_scale * G_orth
    w_new = (
        stochastic_round_bf16(w_new_f32, key=key_w)
        if W_2d.dtype == mx.bfloat16
        else w_new_f32.astype(W_2d.dtype)
    )
    m_packed, s_new = sq4_encode(
        m_new.reshape(t_in, TILE_SIZE, t_out, TILE_SIZE).transpose(0, 2, 1, 3),
        rng_key=key_q,
        reduce_axes=(2, 3),
    )
    return w_new, m_packed, s_new
