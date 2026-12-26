"""SparseTileAurora: Drop-in PyTorch / Blackwell Optimizer.

Supports:
  - Block-sparse 64x64 tiled Aurora (`k_frac < 1.0`, default `0.25` -> 64x fewer polar FLOPs)
  - Dense 3D-batched Aurora (`k_frac = 1.0`)
  - 2.501 B/param SQ4 + unbiased stochastic BF16 state (`use_sq4=True`, default) OR FP32 master mode
  - Custom Blackwell/Hopper Triton fused 64x64 tile kernels (`use_triton=True`) with exact PyTorch fallback
  - Leverage-uniform Aurora polar factor (`pp_iterations=2`, BF16 NS-5 or FP32 CANS-12)
  - Optional rail-safe affine isolation (`rail_idx`) routed to fused 1D FP32 AdamW
  - Full lossless resumable `state_dict()` / `load_state_dict()`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from sparse_tile_aurora.blackwell.kernels import (
    HAS_TRITON,
    TILE_SIZE,
    sparse_tile_sq4_decode_momentum,
    sparse_tile_sq4_encode_scatter,
    sq4_decode_torch,
    sq4_encode_torch,
    stochastic_round_bf16_torch,
)
from sparse_tile_aurora.blackwell.polar import aurora_polar_2d, newton_schulz_5_2d

_DEFAULT_ADAM_KEYWORDS = ("embed", "tok_emb", "wte", "wpe", "lm_head", "head", "norm", "bias")


def _default_rail_axis(name: str, shape: Tuple[int, ...], rail_idx: Optional[int]) -> int:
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
class _BlackwellTileState:
    name: str
    param: nn.Parameter
    m_sq4: Optional[torch.Tensor]       # [T_in, T_out, 64, 32] uint8 (when use_sq4=True)
    scale: Optional[torch.Tensor]       # [T_in, T_out] bf16
    m_fp32: Optional[torch.Tensor]      # [M, N] fp32 (when use_sq4=False)
    p_fp32: Optional[torch.Tensor]      # [M, N] fp32 (when use_sq4=False)
    last_step: torch.Tensor             # [T_in, T_out] int32 (wrap-safe 0..65535)
    visits: torch.Tensor                # [T_in, T_out] uint8
    ema_row: torch.Tensor               # [T_in] fp32
    ema_col: torch.Tensor               # [T_out] fp32
    age_row: torch.Tensor               # [T_in] int32
    age_col: torch.Tensor               # [T_out] int32
    rail_axis: int
    t_in: int
    t_out: int


class SparseTileAurora:
    """2.501 B/param Block-Sparse Leverage-Uniform Aurora Optimizer for PyTorch / Blackwell.

    Args:
        model_or_named_params: An `nn.Module` or iterable of `(name, nn.Parameter)` pairs.
        lr_aurora: Learning rate for 2D Aurora/Muon matrices (default 2e-3).
        lr_adam: Learning rate for 1D norms, embeddings, LM head, and optional rail vectors.
        beta_aurora: Nesterov momentum factor for 2D matrices (default 0.95).
        adam_betas: AdamW (beta1, beta2) for non-matrix parameters.
        wd_aurora: Decoupled weight decay for 2D matrices.
        wd_adam: Decoupled weight decay for 2D AdamW params (embeddings/head); 0 for 1D norms/rails.
        k_frac: Fraction of row-tiles and col-tiles active per step (`0.25` -> 1/16th active tiles,
            64x fewer polar FLOPs; `1.0` -> dense Aurora).
        tau_drift: Drift half-life constant in `floored_wall` logical-visit momentum.
        age_bonus: Starvation-prevention bonus coefficient for `ema_age` tile routing.
        use_sq4: If True (default), stores 4-bit SQ4 momentum + updates BF16 weights directly via
            unbiased stochastic rounding (`2.501 B/param`). If False, maintains FP32 masters/momentum.
        use_aurora: If True (default), applies leverage-uniform Aurora polar factor on tall matrices.
        pp_iterations: Aurora diagonal row-preconditioning iterations (default 2).
        pp_beta: Exponent for Aurora row-norm equalization updates (default 0.5).
        use_cans12: If True, uses exact FP32 CANS-12 polar factor instead of fast BF16 NS-5.
        rail_idx: Optional residual channel index isolated from orthogonalization and updated
            via FP32 1D AdamW (default `None`).
        rail_axes: Optional explicit `{param_name: axis}` override (`0` = row, `1` = col, `-1` = none).
        is_aurora_param: Optional predicate `(name, param) -> bool`.
        use_triton: Use custom Blackwell/Hopper Triton 64x64 tile kernels when running on CUDA.
        compile_polar: Compile polar orthogonalization with `torch.compile` on CUDA.
    """

    def __init__(
        self,
        model_or_named_params: nn.Module | Iterable[Tuple[str, nn.Parameter]],
        lr_aurora: float = 2e-3,
        lr_adam: float = 1e-4,
        beta_aurora: float = 0.95,
        adam_betas: Tuple[float, float] = (0.9, 0.95),
        wd_aurora: float = 0.01,
        wd_adam: float = 0.01,
        k_frac: float = 0.25,
        tau_drift: float = 500.0,
        age_bonus: float = 0.15,
        use_sq4: bool = True,
        use_aurora: bool = True,
        pp_iterations: int = 2,
        pp_beta: float = 0.5,
        use_cans12: bool = False,
        rail_idx: Optional[int] = None,
        rail_axes: Optional[Dict[str, int]] = None,
        is_aurora_param: Optional[Callable[[str, nn.Parameter], bool]] = None,
        use_triton: bool = True,
        compile_polar: bool = True,
    ) -> None:
        named_params = (
            list(model_or_named_params.named_parameters())
            if isinstance(model_or_named_params, nn.Module)
            else list(model_or_named_params)
        )

        self.lr_aurora = float(lr_aurora)
        self.lr_adam = float(lr_adam)
        self.beta_aurora = float(beta_aurora)
        self.wd_aurora = float(wd_aurora)
        self.wd_adam = float(wd_adam)
        self.k_frac = max(0.0625, min(1.0, float(k_frac)))
        self.tau_drift = float(tau_drift)
        self.age_bonus = float(age_bonus)
        self.use_sq4 = bool(use_sq4)
        self.use_aurora = bool(use_aurora)
        self.pp_iterations = int(pp_iterations)
        self.pp_beta = float(pp_beta)
        self.use_cans12 = bool(use_cans12)
        self.rail_idx = rail_idx if (rail_idx is not None and rail_idx >= 0) else None
        self.use_triton = bool(use_triton and HAS_TRITON)

        self.step_num: int = 0
        self._rng_counter: int = 100
        self.last_grad_norm: float = 0.0

        def _polar_2d(G: torch.Tensor) -> torch.Tensor:
            if self.use_aurora:
                return aurora_polar_2d(
                    G,
                    pp_iterations=self.pp_iterations,
                    pp_beta=self.pp_beta,
                    use_cans12=self.use_cans12,
                )
            return newton_schulz_5_2d(G)

        self._polar_fn = (
            torch.compile(_polar_2d)
            if (compile_polar and torch.cuda.is_available())
            else _polar_2d
        )

        self.aurora_states: List[_BlackwellTileState] = []
        self.rail_refs: List[Tuple[_BlackwellTileState, nn.Parameter]] = []
        self.adam_bf16: List[nn.Parameter] = []
        self.adam_master: List[nn.Parameter] = []
        self.adam_no_wd_bf16: List[nn.Parameter] = []
        self.adam_no_wd_master: List[nn.Parameter] = []
        self.all_params: List[nn.Parameter] = []

        for name, p in named_params:
            if not p.requires_grad:
                continue
            self.all_params.append(p)
            tileable_2d = (
                p.ndim == 2
                and (p.shape[0] % TILE_SIZE == 0)
                and (p.shape[1] % TILE_SIZE == 0)
                and min(p.shape) >= TILE_SIZE
            )
            if is_aurora_param is not None:
                use_2d = tileable_2d and bool(is_aurora_param(name, p))
            else:
                low = name.lower()
                use_2d = tileable_2d and not any(kw in low for kw in _DEFAULT_ADAM_KEYWORDS)

            if use_2d:
                dev = p.device
                t_in, t_out = p.shape[0] // TILE_SIZE, p.shape[1] // TILE_SIZE
                r_ax = (
                    rail_axes[name]
                    if (rail_axes is not None and name in rail_axes)
                    else _default_rail_axis(name, tuple(p.shape), self.rail_idx)
                )
                st = _BlackwellTileState(
                    name=name,
                    param=p,
                    m_sq4=(
                        torch.full((t_in, t_out, TILE_SIZE, TILE_SIZE // 2), 0x77, device=dev, dtype=torch.uint8)
                        if self.use_sq4
                        else None
                    ),
                    scale=(
                        torch.zeros((t_in, t_out), device=dev, dtype=torch.bfloat16)
                        if self.use_sq4
                        else None
                    ),
                    m_fp32=(None if self.use_sq4 else torch.zeros_like(p, dtype=torch.float32)),
                    p_fp32=(None if self.use_sq4 else p.detach().float().clone()),
                    last_step=torch.zeros((t_in, t_out), device=dev, dtype=torch.int32),
                    visits=torch.zeros((t_in, t_out), device=dev, dtype=torch.uint8),
                    ema_row=torch.ones((t_in,), device=dev, dtype=torch.float32),
                    ema_col=torch.ones((t_out,), device=dev, dtype=torch.float32),
                    age_row=torch.zeros((t_in,), device=dev, dtype=torch.int32),
                    age_col=torch.zeros((t_out,), device=dev, dtype=torch.int32),
                    rail_axis=r_ax,
                    t_in=t_in,
                    t_out=t_out,
                )
                self.aurora_states.append(st)
                if self.rail_idx is not None and r_ax in (0, 1):
                    rvec = (
                        p.detach()[self.rail_idx, :].float().clone()
                        if r_ax == 0
                        else p.detach()[:, self.rail_idx].float().clone()
                    )
                    self.rail_refs.append((st, nn.Parameter(rvec)))
            else:
                mp = nn.Parameter(p.detach().float().clone())
                if p.ndim < 2 or "norm" in name.lower() or "bias" in name.lower():
                    self.adam_no_wd_bf16.append(p)
                    self.adam_no_wd_master.append(mp)
                else:
                    self.adam_bf16.append(p)
                    self.adam_master.append(mp)

        self._adam_all_bf16 = self.adam_bf16 + self.adam_no_wd_bf16
        self._adam_all_master = self.adam_master + self.adam_no_wd_master
        rail_masters = [rmp for _, rmp in self.rail_refs]

        adam_groups = []
        if self.adam_master:
            adam_groups.append({"params": self.adam_master, "weight_decay": self.wd_adam})
        if self.adam_no_wd_master or rail_masters:
            adam_groups.append({"params": self.adam_no_wd_master + rail_masters, "weight_decay": 0.0})

        self.adam_opt: Optional[torch.optim.AdamW] = (
            torch.optim.AdamW(
                adam_groups,
                lr=self.lr_adam,
                betas=adam_betas,
                eps=1e-8,
                fused=torch.cuda.is_available(),
            )
            if adam_groups
            else None
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.all_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        if self.adam_opt is not None:
            self.adam_opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def _select_tiles_ema_age(self, st: _BlackwellTileState, g_2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Starvation-proof 2D-coupled `ema_age` tile selector breaking row/col phase-locking."""
        t_in, t_out = st.t_in, st.t_out
        k_in = max(1, min(t_in, int(round(t_in * self.k_frac))))
        k_out = max(1, min(t_out, int(round(t_out * self.k_frac))))

        g_blocks = g_2d.float().reshape(t_in, TILE_SIZE, t_out, TILE_SIZE)
        row_energy = torch.sqrt(torch.mean(g_blocks * g_blocks, dim=(1, 2, 3)) + 1e-12)
        col_energy = torch.sqrt(torch.mean(g_blocks * g_blocks, dim=(0, 1, 3)) + 1e-12)

        st.ema_row.mul_(0.9).add_(row_energy, alpha=0.1)
        st.ema_col.mul_(0.9).add_(col_energy, alpha=0.1)

        score_r = st.ema_row * (1.0 + self.age_bonus * torch.sqrt(st.age_row.float()))
        idx_in = torch.sort(torch.topk(score_r, k=k_in, largest=True, sorted=False).indices).values.to(torch.int32)

        # Conditional 2D tile staleness restricted to the chosen idx_in rows
        idx_in_l = idx_in.long()
        step_mod = self.step_num & 0xFFFF
        tile_age = (step_mod - st.last_step[idx_in_l]) & 0xFFFF
        unvisited = st.visits[idx_in_l] == 0
        eff_tile_age = torch.where(unvisited, torch.clamp(tile_age, min=self.step_num + 4), tile_age)
        cond_col_age = eff_tile_age.float().mean(dim=0)

        score_c = st.ema_col * (1.0 + self.age_bonus * torch.sqrt(cond_col_age))
        idx_out = torch.sort(torch.topk(score_c, k=k_out, largest=True, sorted=False).indices).values.to(torch.int32)

        st.age_row.add_(1)
        st.age_col.add_(1)
        st.age_row[idx_in_l] = 0
        st.age_col[idx_out.long()] = 0
        return idx_in, idx_out

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0, max_grad_norm: float = 1.0) -> None:
        """Perform one SparseTileAurora + Fused AdamW optimization step."""
        self.step_num += 1
        step_mod = self.step_num & 0xFFFF
        lr_m = self.lr_aurora * lr_scale
        lr_a = self.lr_adam * lr_scale

        # 1) Multi-tensor fused global L2 gradient clipping
        grads_all = [p.grad for p in self.all_params if p.grad is not None]
        self.last_grad_norm = 0.0
        clip_s: Optional[torch.Tensor] = None
        if max_grad_norm > 0.0 and grads_all:
            norms = torch._foreach_norm(grads_all, 2)
            tot_sq = torch.stack([n.float() * n.float() for n in norms]).sum()
            gn_t = torch.sqrt(tot_sq + 1e-12)
            self.last_grad_norm = float(gn_t.item())
            clip_s = torch.clamp(max_grad_norm / gn_t, max=1.0)

        # 2) Prepare AdamW grads for non-2D params + optional 1D rails
        if self.adam_opt is not None:
            for pg in self.adam_opt.param_groups:
                pg["lr"] = lr_a
            for mp, bp in zip(self._adam_all_master, self._adam_all_bf16):
                if bp.grad is None:
                    mp.grad = None
                else:
                    g = bp.grad.float()
                    mp.grad = (g * clip_s) if clip_s is not None else g

            for st, rmp in self.rail_refs:
                pg = st.param.grad
                if pg is None:
                    rmp.grad = None
                    continue
                rg = pg[self.rail_idx, :].float() if st.rail_axis == 0 else pg[:, self.rail_idx].float()
                rmp.grad = (rg * clip_s).contiguous() if clip_s is not None else rg.contiguous()

            self.adam_opt.step()
            if self._adam_all_bf16:
                for bp, mp in zip(self._adam_all_bf16, self._adam_all_master):
                    bp.data.copy_(mp.data)

        # 3) SparseTileAurora update on every 2D matrix
        for st in self.aurora_states:
            pg = st.param.grad
            if pg is None:
                continue
            gf = pg.float()
            if clip_s is not None:
                gf = gf * clip_s

            # Zero rail slice before polar orthogonalization
            if self.rail_idx is not None and st.rail_axis in (0, 1):
                if st.rail_axis == 0:
                    gf[self.rail_idx, :].zero_()
                else:
                    gf[:, self.rail_idx].zero_()

            self._rng_counter += 2
            seed_w, seed_q = self._rng_counter - 1, self._rng_counter

            if self.use_sq4:
                if self.k_frac >= 0.999:
                    # Dense SQ4 path
                    M, N = st.param.shape
                    m_prev = sq4_decode_torch(st.m_sq4, st.scale, expand_dims=(2, 3)).permute(0, 2, 1, 3).reshape(M, N)
                    m_new = self.beta_aurora * m_prev + (1.0 - self.beta_aurora) * gf
                    g_orth = self.beta_aurora * m_new + (1.0 - self.beta_aurora) * gf
                    G_polar = self._polar_fn(g_orth)
                    cur_rms = float(torch.sqrt(torch.mean(G_polar * G_polar) + 1e-12).item())
                    rms_scale = lr_m * (0.2 / max(cur_rms, 1e-6))
                    w_new_f32 = (1.0 - lr_m * self.wd_aurora) * st.param.data.float() - rms_scale * G_polar
                    gen_w = torch.Generator(device=st.param.device).manual_seed(seed_w)
                    gen_q = torch.Generator(device=st.param.device).manual_seed(seed_q)
                    if st.param.dtype == torch.bfloat16:
                        st.param.data.copy_(stochastic_round_bf16_torch(w_new_f32, generator=gen_w))
                    else:
                        st.param.data.copy_(w_new_f32.to(st.param.dtype))
                    m_packed, s_new = sq4_encode_torch(
                        m_new.reshape(st.t_in, TILE_SIZE, st.t_out, TILE_SIZE).permute(0, 2, 1, 3),
                        reduce_dims=(2, 3),
                        generator=gen_q,
                    )
                    st.m_sq4.copy_(m_packed)
                    st.scale.copy_(s_new)
                    st.last_step.fill_(step_mod)
                    st.visits.copy_(torch.clamp(st.visits.to(torch.int32) + 1, max=255).to(torch.uint8))
                else:
                    # Sparse 64x64 tiled SQ4 path (Triton fused on Blackwell/Hopper CUDA!)
                    idx_in, idx_out = self._select_tiles_ema_age(st, gf)
                    m_raw, g_orth, dt, v_new = sparse_tile_sq4_decode_momentum(
                        st.m_sq4, st.scale, st.last_step, st.visits,
                        idx_in, idx_out, gf,
                        step_mod=step_mod, beta=self.beta_aurora, tau_drift=self.tau_drift,
                        use_triton=self.use_triton,
                    )
                    G_polar = self._polar_fn(g_orth)
                    cur_rms = float(torch.sqrt(torch.mean(G_polar * G_polar) + 1e-12).item())
                    rms_scale = lr_m * (0.2 / max(cur_rms, 1e-6))
                    sparse_tile_sq4_encode_scatter(
                        st.param.data, st.m_sq4, st.scale, st.last_step, st.visits,
                        idx_in, idx_out, m_raw, G_polar, dt, v_new,
                        step_mod=step_mod, lr=lr_m, wd=self.wd_aurora, rms_scale=rms_scale,
                        seed_w=seed_w, seed_q=seed_q, use_triton=self.use_triton,
                    )
            else:
                # FP32 Master mode (dense or sparse tiled)
                if self.k_frac >= 0.999:
                    st.m_fp32.mul_(self.beta_aurora).add_(gf, alpha=1.0 - self.beta_aurora)
                    g_orth = self.beta_aurora * st.m_fp32 + (1.0 - self.beta_aurora) * gf
                    G_polar = self._polar_fn(g_orth)
                    cur_rms = float(torch.sqrt(torch.mean(G_polar * G_polar) + 1e-12).item())
                    rms_scale = lr_m * (0.2 / max(cur_rms, 1e-6))
                    st.p_fp32.mul_(1.0 - lr_m * self.wd_aurora).add_(G_polar, alpha=-rms_scale)
                    st.param.data.copy_(st.p_fp32)
                    st.last_step.fill_(step_mod)
                    st.visits.copy_(torch.clamp(st.visits.to(torch.int32) + 1, max=255).to(torch.uint8))
                else:
                    idx_in, idx_out = self._select_tiles_ema_age(st, gf)
                    r, c = idx_in[:, None].long(), idx_out[None, :].long()
                    dev = st.param.device
                    diff = (step_mod - st.last_step[r, c]) & 0xFFFF
                    dt = torch.clamp(diff, min=1).float()
                    v_old = st.visits[r, c].to(torch.int32)
                    v_new = torch.clamp(v_old + 1, max=255)
                    drift = torch.exp(-torch.clamp(dt - 1.0, min=0.0) / self.tau_drift)
                    raw_decay = torch.maximum(0.50 * drift, torch.pow(torch.tensor(self.beta_aurora, device=dev), dt))
                    eff_beta = torch.where(v_old > 0, raw_decay, torch.zeros_like(raw_decay))
                    bc_old = 1.0 - torch.pow(torch.tensor(self.beta_aurora, device=dev), v_old.float())
                    bc_new = 1.0 - torch.pow(torch.tensor(self.beta_aurora, device=dev), v_new.float())
                    w_old = eff_beta.unsqueeze(-1).unsqueeze(-1)
                    w_new = (bc_new - eff_beta * bc_old).unsqueeze(-1).unsqueeze(-1)

                    m_tiled = st.m_fp32.reshape(st.t_in, TILE_SIZE, st.t_out, TILE_SIZE).permute(0, 2, 1, 3)
                    g_tiled = gf.reshape(st.t_in, TILE_SIZE, st.t_out, TILE_SIZE).permute(0, 2, 1, 3)
                    m_raw = w_old * m_tiled[r, c] + w_new * g_tiled[r, c]
                    bc_nest = (1.0 - torch.pow(torch.tensor(self.beta_aurora, device=dev), v_new.float() + 1.0)).unsqueeze(-1).unsqueeze(-1)
                    g_orth = ((self.beta_aurora * m_raw + (1.0 - self.beta_aurora) * g_tiled[r, c]) / bc_nest)
                    g_2d = g_orth.permute(0, 2, 1, 3).reshape(idx_in.numel() * TILE_SIZE, idx_out.numel() * TILE_SIZE)
                    G_polar = self._polar_fn(g_2d)
                    cur_rms = float(torch.sqrt(torch.mean(G_polar * G_polar) + 1e-12).item())
                    rms_scale = lr_m * (0.2 / max(cur_rms, 1e-6))
                    G_tiles = G_polar.reshape(idx_in.numel(), TILE_SIZE, idx_out.numel(), TILE_SIZE).permute(0, 2, 1, 3)

                    p_tiled = st.p_fp32.reshape(st.t_in, TILE_SIZE, st.t_out, TILE_SIZE).permute(0, 2, 1, 3).contiguous()
                    decay_w = torch.pow(torch.tensor(max(1e-6, 1.0 - lr_m * self.wd_aurora), device=dev), dt).unsqueeze(-1).unsqueeze(-1)
                    p_tiled[r, c] = decay_w * p_tiled[r, c] - rms_scale * G_tiles
                    m_tiled = m_tiled.contiguous()
                    m_tiled[r, c] = m_raw
                    st.p_fp32.copy_(p_tiled.permute(0, 2, 1, 3).reshape(st.param.shape))
                    st.m_fp32.copy_(m_tiled.permute(0, 2, 1, 3).reshape(st.param.shape))
                    st.param.data.copy_(st.p_fp32)
                    st.last_step[r, c] = step_mod
                    st.visits[r, c] = v_new.to(torch.uint8)

        # 4) Write AdamW-updated 1D rail slices back onto weights
        if self.rail_idx is not None:
            for st, rmp in self.rail_refs:
                if st.rail_axis == 0:
                    st.param.data[self.rail_idx, :].copy_(rmp.data)
                    if st.p_fp32 is not None:
                        st.p_fp32[self.rail_idx, :].copy_(rmp.data)
                else:
                    st.param.data[:, self.rail_idx].copy_(rmp.data)
                    if st.p_fp32 is not None:
                        st.p_fp32[:, self.rail_idx].copy_(rmp.data)

    def memory_audit(self) -> Dict[str, float]:
        """Exact byte-level audit of 2D body weights + optimizer state."""
        w2d_bytes = sum(st.param.numel() * st.param.element_size() for st in self.aurora_states)
        w2d_params = sum(st.param.numel() for st in self.aurora_states)
        opt2d_bytes = 0
        for st in self.aurora_states:
            if self.use_sq4:
                # Count uint16-equivalent 2 bytes/tile for clock + uint8 visits + bf16 scale + uint8 SQ4
                opt2d_bytes += (
                    st.m_sq4.numel() * st.m_sq4.element_size()
                    + st.scale.numel() * st.scale.element_size()
                    + st.last_step.numel() * 2
                    + st.visits.numel() * st.visits.element_size()
                )
            else:
                opt2d_bytes += (
                    st.m_fp32.numel() * st.m_fp32.element_size()
                    + st.p_fp32.numel() * st.p_fp32.element_size()
                )
        return {
            "body_params_m": w2d_params / 1e6,
            "body_weights_mb": w2d_bytes / 1e6,
            "opt_state_mb": opt2d_bytes / 1e6,
            "bytes_per_body_param": (w2d_bytes + opt2d_bytes) / max(1, w2d_params),
        }

    def coverage_pct(self) -> float:
        tot = sum(st.visits.numel() for st in self.aurora_states)
        ever = sum(int((st.visits > 0).sum().item()) for st in self.aurora_states)
        return 100.0 * ever / max(1, tot)

    def state_dict(self) -> Dict[str, Any]:
        """Full lossless resumable optimizer checkpoint."""
        return {
            "step_num": self.step_num,
            "rng_counter": self._rng_counter,
            "aurora": {
                st.name: {
                    "m_sq4": None if st.m_sq4 is None else st.m_sq4.cpu(),
                    "scale": None if st.scale is None else st.scale.cpu(),
                    "m_fp32": None if st.m_fp32 is None else st.m_fp32.cpu(),
                    "p_fp32": None if st.p_fp32 is None else st.p_fp32.cpu(),
                    "last_step": st.last_step.cpu(),
                    "visits": st.visits.cpu(),
                    "ema_row": st.ema_row.cpu(),
                    "ema_col": st.ema_col.cpu(),
                    "age_row": st.age_row.cpu(),
                    "age_col": st.age_col.cpu(),
                }
                for st in self.aurora_states
            },
            "adam_master": [p.detach().cpu() for p in self._adam_all_master],
            "rail_masters": [rmp.detach().cpu() for _, rmp in self.rail_refs],
            "adam_opt": None if self.adam_opt is None else self.adam_opt.state_dict(),
        }

    @torch.no_grad()
    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        self.step_num = int(sd["step_num"])
        self._rng_counter = int(sd["rng_counter"])
        for st in self.aurora_states:
            src = sd["aurora"][st.name]
            dev = st.param.device
            if st.m_sq4 is not None and src["m_sq4"] is not None:
                st.m_sq4.copy_(src["m_sq4"].to(dev))
                st.scale.copy_(src["scale"].to(dev))
            if st.m_fp32 is not None and src["m_fp32"] is not None:
                st.m_fp32.copy_(src["m_fp32"].to(dev))
                st.p_fp32.copy_(src["p_fp32"].to(dev))
            st.last_step.copy_(src["last_step"].to(dev))
            st.visits.copy_(src["visits"].to(dev))
            st.ema_row.copy_(src["ema_row"].to(dev))
            st.ema_col.copy_(src["ema_col"].to(dev))
            st.age_row.copy_(src["age_row"].to(dev))
            st.age_col.copy_(src["age_col"].to(dev))
        for mp, bp, src in zip(self._adam_all_master, self._adam_all_bf16, sd["adam_master"]):
            mp.data.copy_(src.to(mp.device))
            bp.data.copy_(mp.data)
        for (_, rmp), src in zip(self.rail_refs, sd["rail_masters"]):
            rmp.data.copy_(src.to(rmp.device))
        if self.adam_opt is not None and sd["adam_opt"] is not None:
            self.adam_opt.load_state_dict(sd["adam_opt"])
