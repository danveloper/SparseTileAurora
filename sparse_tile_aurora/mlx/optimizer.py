"""SparseTileAuroraMLX: General-purpose Apple Silicon MLX Optimizer.

Supports both raw weight dictionaries (`Dict[str, mx.array]`) and arbitrary
`mlx.nn.Module` parameter trees via `update(model, grads)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Set, Tuple

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from sparse_tile_aurora.mlx.kernels import (
    TILE_SIZE,
    dense_aurora_sq4_kernel,
    sparse_tile_aurora_sq4_kernel,
)

# Common Transformer 1D/embedding parameter substrings that should use AdamW instead of polar updates
_DEFAULT_ADAM_KEYWORDS = ("embed", "tok_emb", "wte", "wpe", "lm_head", "head", "norm", "bias")


def _default_rail_axis(name: str, shape: Tuple[int, ...], rail_idx: Optional[int]) -> int:
    """Infer affine ballast rail axis for standard Transformer projection names (opt-in when rail_idx is set)."""
    if rail_idx is None or len(shape) != 2:
        return -1
    low = name.lower()
    in_proj = (".wq.", ".wk.", ".wv.", ".wkv.", ".wqkv.", ".q_proj.", ".k_proj.", ".v_proj.", ".gate.", ".up.", ".gate_proj.", ".up_proj.", ".w1.", ".w3.")
    out_proj = (".wo.", ".o_proj.", ".down.", ".down_proj.", ".w2.")
    if any(tok in low for tok in in_proj) and rail_idx < shape[1]:
        return 1
    if any(tok in low for tok in out_proj) and rail_idx < shape[0]:
        return 0
    return -1


@dataclass
class _TileState:
    m_sq4: mx.array        # [T_in, T_out, 64, 32] uint8
    scale: mx.array        # [T_in, T_out] bf16
    last_step: mx.array    # [T_in, T_out] uint16
    visits: mx.array       # [T_in, T_out] uint8
    ema_row: mx.array      # [T_in] fp32
    ema_col: mx.array      # [T_out] fp32
    age_row: mx.array      # [T_in] int32
    age_col: mx.array      # [T_out] int32
    rail_axis: int         # 0 (output proj), 1 (input proj), or -1 (none)
    t_in: int
    t_out: int


@dataclass
class _AdamState:
    master: mx.array
    m: mx.array
    v: mx.array
    wd: float


class SparseTileAuroraMLX:
    """2.501 B/param Block-Sparse Leverage-Uniform Aurora Optimizer for Apple Silicon MLX.

    Args:
        weights: Initial parameter dictionary (`Dict[str, mx.array]`) or `mlx.nn.Module`.
        lr_aurora: Learning rate for 2D Aurora/Muon matrices.
        lr_adam: Learning rate for 1D norms, embeddings, LM head, and optional rail vectors.
        beta_aurora: Nesterov momentum factor for 2D matrices (default 0.95).
        adam_betas: AdamW (beta1, beta2) for non-matrix parameters.
        wd_aurora: Decoupled weight decay for 2D matrices.
        wd_adam: Decoupled weight decay for 2D AdamW params (embeddings/head); 0 for 1D norms/rails.
        k_frac: Fraction of row-tiles and col-tiles active per step (`0.25` -> 1/16th active tiles,
            64x fewer orthogonalization FLOPs; `1.0` -> dense Aurora).
        tau_drift: Drift half-life constant in `floored_wall` logical-visit momentum.
        age_bonus: Starvation-prevention bonus coefficient for `ema_age` tile routing.
        use_aurora: If True (default), applies leverage-uniform Aurora polar factor on tall matrices;
            if False, uses standard Muon Newton-Schulz-5.
        pp_iterations: Number of Aurora diagonal row-preconditioning iterations (default 2).
        pp_beta: Exponent for Aurora row-norm equalization updates (default 0.5).
        use_cans12: If True, uses exact FP32 CANS-12 polar factor instead of fast BF16 NS-5.
        rail_idx: Optional residual channel index isolated from orthogonalization and updated
            via FP32 1D AdamW (e.g., `d_model - 1` for spectral-grafted models; `None` by default).
        rail_axes: Optional explicit `{param_name: axis}` override (`0` = row, `1` = col, `-1` = none).
        is_aurora_param: Optional predicate `(name, array) -> bool` selecting which 2D params use Aurora.
        frozen_keys: Optional set of parameter names excluded from updates.
        compile_kernels: Compile MLX sparse/dense kernels with `mx.compile` (default True).
    """

    def __init__(
        self,
        weights: Any,
        lr_aurora: float = 2e-3,
        lr_adam: float = 1e-4,
        beta_aurora: float = 0.95,
        adam_betas: Tuple[float, float] = (0.9, 0.95),
        wd_aurora: float = 0.01,
        wd_adam: float = 0.01,
        k_frac: float = 0.25,
        tau_drift: float = 500.0,
        age_bonus: float = 0.15,
        use_aurora: bool = True,
        pp_iterations: int = 2,
        pp_beta: float = 0.5,
        use_cans12: bool = False,
        rail_idx: Optional[int] = None,
        rail_axes: Optional[Dict[str, int]] = None,
        is_aurora_param: Optional[Callable[[str, mx.array], bool]] = None,
        frozen_keys: Optional[Set[str]] = None,
        compile_kernels: bool = True,
    ) -> None:
        if hasattr(weights, "trainable_parameters"):
            weights = dict(tree_flatten(weights.trainable_parameters()))
        elif not isinstance(weights, dict):
            weights = dict(tree_flatten(weights))

        self.lr_aurora = float(lr_aurora)
        self.lr_adam = float(lr_adam)
        self.beta_aurora = float(beta_aurora)
        self.adam_b1, self.adam_b2 = adam_betas
        self.wd_aurora = float(wd_aurora)
        self.wd_adam = float(wd_adam)
        self.k_frac = max(0.0625, min(1.0, float(k_frac)))
        self.tau_drift = float(tau_drift)
        self.age_bonus = float(age_bonus)
        self.use_aurora = bool(use_aurora)
        self.pp_iterations = int(pp_iterations)
        self.pp_beta = float(pp_beta)
        self.use_cans12 = bool(use_cans12)
        self.rail_idx = rail_idx if (rail_idx is not None and rail_idx >= 0) else None
        self.frozen_keys: Set[str] = set(frozen_keys or ())

        self.step_num: int = 0
        self._rng_counter: int = 0
        self._beta_arr = mx.array(self.beta_aurora, dtype=mx.float32)
        self._wd_arr = mx.array(self.wd_aurora, dtype=mx.float32)
        self._tau_arr = mx.array(self.tau_drift, dtype=mx.float32)

        def _k_sparse(W_t, M_q, S_b, ls, vis, ii, io, dW_c, st_a, lr_a, b_a, wd_a, tau_a, rk):
            return sparse_tile_aurora_sq4_kernel(
                W_t, M_q, S_b, ls, vis, ii, io, dW_c, st_a, lr_a, b_a, wd_a, tau_a, rk,
                use_aurora=self.use_aurora,
                pp_iterations=self.pp_iterations,
                pp_beta=self.pp_beta,
                use_cans12=self.use_cans12,
            )

        def _k_dense(W_2, M_q, S_b, dW_2, lr_a, b_a, wd_a, rk):
            return dense_aurora_sq4_kernel(
                W_2, M_q, S_b, dW_2, lr_a, b_a, wd_a, rk,
                use_aurora=self.use_aurora,
                pp_iterations=self.pp_iterations,
                pp_beta=self.pp_beta,
                use_cans12=self.use_cans12,
            )

        self._sparse_fn = mx.compile(_k_sparse) if compile_kernels else _k_sparse
        self._dense_fn = mx.compile(_k_dense) if compile_kernels else _k_dense

        self.aurora_states: Dict[str, _TileState] = {}
        self.rail_states: Dict[str, _AdamState] = {}
        self.adam_states: Dict[str, _AdamState] = {}

        for k, w in weights.items():
            if k in self.frozen_keys:
                continue
            tileable_2d = (
                w.ndim == 2
                and (w.shape[0] % TILE_SIZE == 0)
                and (w.shape[1] % TILE_SIZE == 0)
                and min(w.shape) >= TILE_SIZE
            )
            if is_aurora_param is not None:
                use_2d = tileable_2d and bool(is_aurora_param(k, w))
            else:
                low = k.lower()
                use_2d = tileable_2d and not any(kw in low for kw in _DEFAULT_ADAM_KEYWORDS)

            if use_2d:
                t_in, t_out = w.shape[0] // TILE_SIZE, w.shape[1] // TILE_SIZE
                if rail_axes is not None and k in rail_axes:
                    r_ax = rail_axes[k]
                else:
                    r_ax = _default_rail_axis(k, w.shape, self.rail_idx)

                self.aurora_states[k] = _TileState(
                    m_sq4=mx.full((t_in, t_out, TILE_SIZE, TILE_SIZE // 2), 0x77, dtype=mx.uint8),
                    scale=mx.zeros((t_in, t_out), dtype=mx.bfloat16),
                    last_step=mx.zeros((t_in, t_out), dtype=mx.uint16),
                    visits=mx.zeros((t_in, t_out), dtype=mx.uint8),
                    ema_row=mx.ones((t_in,), dtype=mx.float32),
                    ema_col=mx.ones((t_out,), dtype=mx.float32),
                    age_row=mx.zeros((t_in,), dtype=mx.int32),
                    age_col=mx.zeros((t_out,), dtype=mx.int32),
                    rail_axis=r_ax,
                    t_in=t_in,
                    t_out=t_out,
                )
                if self.rail_idx is not None and r_ax in (0, 1):
                    rvec = (w[self.rail_idx, :] if r_ax == 0 else w[:, self.rail_idx]).astype(mx.float32)
                    self.rail_states[k] = _AdamState(
                        master=rvec, m=mx.zeros_like(rvec), v=mx.zeros_like(rvec), wd=0.0
                    )
            else:
                wf = w.astype(mx.float32)
                wd = 0.0 if (w.ndim < 2 or "norm" in k.lower() or "bias" in k.lower()) else self.wd_adam
                self.adam_states[k] = _AdamState(
                    master=wf, m=mx.zeros_like(wf), v=mx.zeros_like(wf), wd=wd
                )

    def _next_rng_key(self) -> mx.array:
        self._rng_counter += 1
        return mx.random.key(self._rng_counter)

    def _adam_update_1d(self, st: _AdamState, g: mx.array, lr: float) -> mx.array:
        b1, b2 = self.adam_b1, self.adam_b2
        st.m = b1 * st.m + (1.0 - b1) * g
        st.v = b2 * st.v + (1.0 - b2) * (g * g)
        m_hat = st.m / (1.0 - (b1 ** self.step_num))
        v_hat = st.v / (1.0 - (b2 ** self.step_num))
        if st.wd > 0.0:
            st.master = st.master * (1.0 - lr * st.wd)
        st.master = st.master - lr * m_hat / (mx.sqrt(v_hat) + 1e-8)
        return st.master

    def _select_tiles_ema_age(self, st: _TileState, g_2d: mx.array) -> Tuple[mx.array, mx.array]:
        """Starvation-proof 2D-coupled `ema_age` tile selector returning sorted `(idx_in, idx_out)`.

        First selects `k_in` row-blocks by EMA gradient energy + row age, then scores
        column-blocks using conditional 2D tile staleness restricted to the chosen `idx_in`
        rows. Conditioning columns on `idx_in` breaks row/col phase-locking and guarantees
        100% 2D tile coverage at every sparsity ratio `k_frac`.
        """
        t_in, t_out = st.t_in, st.t_out
        k_in = max(1, min(t_in, int(round(t_in * self.k_frac))))
        k_out = max(1, min(t_out, int(round(t_out * self.k_frac))))

        gf = g_2d.astype(mx.float32)
        g_blocks = gf.reshape(t_in, TILE_SIZE, t_out, TILE_SIZE)
        row_energy = mx.sqrt(mx.mean(g_blocks * g_blocks, axis=(1, 2, 3)) + 1e-12)
        col_energy = mx.sqrt(mx.mean(g_blocks * g_blocks, axis=(0, 1, 3)) + 1e-12)

        st.ema_row = 0.9 * st.ema_row + 0.1 * row_energy
        st.ema_col = 0.9 * st.ema_col + 0.1 * col_energy

        score_r = st.ema_row * (1.0 + self.age_bonus * mx.sqrt(st.age_row.astype(mx.float32)))
        idx_in = mx.sort(mx.argpartition(-score_r, kth=k_in - 1)[:k_in]).astype(mx.int32)

        # Conditional 2D staleness over the selected rows (breaks row/col lockstep cycles!)
        step_mod = mx.array(self.step_num & 0xFFFF, dtype=mx.int32)
        tile_age = (step_mod - st.last_step[idx_in].astype(mx.int32)) & mx.array(0xFFFF, dtype=mx.int32)
        unvisited = st.visits[idx_in] == 0
        eff_tile_age = mx.where(unvisited, mx.maximum(tile_age, mx.array(self.step_num + 4, dtype=mx.int32)), tile_age)
        cond_col_age = mx.mean(eff_tile_age.astype(mx.float32), axis=0)

        score_c = st.ema_col * (1.0 + self.age_bonus * mx.sqrt(cond_col_age))
        idx_out = mx.sort(mx.argpartition(-score_c, kth=k_out - 1)[:k_out]).astype(mx.int32)

        age_r = st.age_row + 1
        age_c = st.age_col + 1
        age_r[idx_in] = 0
        age_c[idx_out] = 0
        st.age_row, st.age_col = age_r, age_c
        return idx_in, idx_out

    def step(
        self,
        weights: Dict[str, mx.array],
        grads: Dict[str, mx.array],
        lr_scale: float = 1.0,
        max_grad_norm: float = 1.0,
    ) -> Dict[str, mx.array]:
        """Run one full SparseTileAurora + AdamW step on flat MLX weight/grad dictionaries."""
        self.step_num += 1
        lr_m = self.lr_aurora * lr_scale
        lr_a = self.lr_adam * lr_scale

        # 1) Global L2 grad-norm clipping
        if max_grad_norm > 0.0:
            sq_sum = mx.array(0.0, dtype=mx.float32)
            for k, g in grads.items():
                if k in self.frozen_keys or g is None:
                    continue
                gf = g.astype(mx.float32)
                sq_sum = sq_sum + mx.sum(gf * gf)
            gnorm = mx.sqrt(sq_sum + 1e-12)
            clip_s = mx.minimum(
                mx.array(1.0, dtype=mx.float32),
                mx.array(max_grad_norm, dtype=mx.float32) / gnorm,
            )
        else:
            clip_s = mx.array(1.0, dtype=mx.float32)

        new_weights = dict(weights)
        step_arr = mx.array(self.step_num & 0xFFFF, dtype=mx.int32)
        lr_m_arr = mx.array(lr_m, dtype=mx.float32)

        # 2) AdamW on 1D norms, embeddings, LM head
        for k, ast in self.adam_states.items():
            g = grads.get(k)
            if g is None:
                continue
            updated = self._adam_update_1d(ast, g.astype(mx.float32) * clip_s, lr_a)
            new_weights[k] = updated.astype(weights[k].dtype)

        # 3) SparseTileAurora on 2D matrices
        pending_flush = []
        for m_idx, (k, st) in enumerate(self.aurora_states.items()):
            g = grads.get(k)
            if g is None:
                continue
            w = weights[k]
            gf = g.astype(mx.float32) * clip_s

            updated_rail = None
            if self.rail_idx is not None and st.rail_axis in (0, 1):
                rst = self.rail_states[k]
                if st.rail_axis == 0:
                    g_rail = gf[self.rail_idx, :]
                    gf = gf.at[self.rail_idx, :].multiply(0.0)
                else:
                    g_rail = gf[:, self.rail_idx]
                    gf = gf.at[:, self.rail_idx].multiply(0.0)
                updated_rail = self._adam_update_1d(rst, g_rail, lr_a).astype(w.dtype)

            rng_key = self._next_rng_key()
            t_in, t_out = st.t_in, st.t_out
            if self.k_frac >= 0.999:
                w_new, m_new, s_new = self._dense_fn(
                    w, st.m_sq4, st.scale, gf, lr_m_arr, self._beta_arr, self._wd_arr, rng_key
                )
                st.m_sq4, st.scale = m_new, s_new
                st.last_step = mx.full((t_in, t_out), self.step_num & 0xFFFF, dtype=mx.uint16)
                st.visits = mx.minimum(
                    mx.array(255, dtype=mx.int32), st.visits.astype(mx.int32) + 1
                ).astype(mx.uint8)
            else:
                idx_in, idx_out = self._select_tiles_ema_age(st, gf)
                g_tiled = gf.reshape(t_in, TILE_SIZE, t_out, TILE_SIZE).transpose(0, 2, 1, 3)
                dW_compact = (
                    g_tiled[idx_in[:, None], idx_out[None, :]]
                    .transpose(0, 2, 1, 3)
                    .reshape(idx_in.shape[0] * TILE_SIZE, idx_out.shape[0] * TILE_SIZE)
                )
                w_tiled = w.reshape(t_in, TILE_SIZE, t_out, TILE_SIZE).transpose(0, 2, 1, 3)
                w_tiled, st.m_sq4, st.scale, st.last_step, st.visits = self._sparse_fn(
                    w_tiled, st.m_sq4, st.scale, st.last_step, st.visits,
                    idx_in, idx_out, dW_compact,
                    step_arr, lr_m_arr, self._beta_arr, self._wd_arr, self._tau_arr, rng_key,
                )
                w_new = w_tiled.transpose(0, 2, 1, 3).reshape(t_in * TILE_SIZE, t_out * TILE_SIZE)

            if updated_rail is not None:
                if st.rail_axis == 0:
                    w_new[self.rail_idx, :] = updated_rail
                else:
                    w_new[:, self.rail_idx] = updated_rail

            new_weights[k] = w_new
            pending_flush.extend([w_new, st.m_sq4, st.scale, st.last_step, st.visits])
            if (m_idx + 1) % 12 == 0:
                mx.eval(*pending_flush)
                pending_flush.clear()

        if pending_flush:
            mx.eval(*pending_flush)
        return new_weights

    def update(self, model: Any, grads: Any, lr_scale: float = 1.0, max_grad_norm: float = 1.0) -> None:
        """Drop-in `mlx.nn.Module` update wrapper (`opt.update(model, grads)`)."""
        flat_w = dict(tree_flatten(model.trainable_parameters()))
        flat_g = dict(tree_flatten(grads))
        updated = self.step(flat_w, flat_g, lr_scale=lr_scale, max_grad_norm=max_grad_norm)
        model.update(tree_unflatten(list(updated.items())))

    def memory_audit(self, weights: Any) -> Dict[str, float]:
        """Exact byte-level audit of 2D body weights + SQ4 SparseTileAurora persistent state."""
        if hasattr(weights, "trainable_parameters"):
            weights = dict(tree_flatten(weights.trainable_parameters()))
        w2d_bytes = sum(int(weights[k].nbytes) for k in self.aurora_states)
        w2d_params = sum(int(weights[k].size) for k in self.aurora_states)
        opt2d_bytes = sum(
            int(st.m_sq4.nbytes + st.scale.nbytes + st.last_step.nbytes + st.visits.nbytes)
            for st in self.aurora_states.values()
        )
        rail_bytes = sum(int(st.master.nbytes + st.m.nbytes + st.v.nbytes) for st in self.rail_states.values())
        adam_bytes = sum(int(st.master.nbytes + st.m.nbytes + st.v.nbytes) for st in self.adam_states.values())
        return {
            "body_params_m": w2d_params / 1e6,
            "body_weights_mb": w2d_bytes / 1e6,
            "sq4_opt_state_mb": opt2d_bytes / 1e6,
            "rail_adam_mb": rail_bytes / 1e6,
            "other_adam_mb": adam_bytes / 1e6,
            "bytes_per_body_param": (w2d_bytes + opt2d_bytes) / max(1, w2d_params),
        }

    def coverage_pct(self) -> float:
        """Percentage of 64x64 tiles visited at least once."""
        tot = sum(int(st.visits.size) for st in self.aurora_states.values())
        ever = sum(int(mx.sum(st.visits > 0).item()) for st in self.aurora_states.values())
        return 100.0 * ever / max(1, tot)
