"""Unit test suite for the Apple Silicon MLX backend of SparseTileAurora."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from sparse_tile_aurora.mlx import (
    SparseTileAuroraMLX,
    aurora_polar_2d,
    newton_schulz_5,
    sq4_decode,
    sq4_encode,
    stochastic_round_bf16,
)


def test_sq4_unbiasedness():
    x = mx.random.normal((64, 64), dtype=mx.float32, key=mx.random.key(0)) * 0.25
    acc = mx.zeros_like(x)
    draws = 64
    for i in range(draws):
        p, s = sq4_encode(x, rng_key=mx.random.key(1000 + i), reduce_axes=(-2, -1))
        acc = acc + sq4_decode(p, s, expand_axes=(-2, -1))
    mean_err = float(mx.mean(mx.abs(acc / draws - x)).item())
    assert mean_err < 0.015, f"SQ4 unbiasedness error too large: {mean_err}"


def test_stochastic_bf16_unbiasedness():
    # Sub-ULP increment (1e-4 on 1.0 is completely lost by deterministic round-to-nearest BF16!)
    base = mx.ones((64, 64), dtype=mx.float32) + 5e-4
    acc = mx.zeros_like(base)
    draws = 128
    for i in range(draws):
        r = stochastic_round_bf16(base, key=mx.random.key(5000 + i))
        acc = acc + r.astype(mx.float32)
    est = float(mx.mean(acc / draws).item())
    assert abs(est - 1.0005) < 4e-4, f"Stochastic BF16 rounding biased: got {est}"


def test_aurora_row_uniformity_and_zero_row_safety():
    # Create a badly conditioned tall matrix with 50x row-norm skew + 1 exact zero row
    G = mx.random.normal((512, 128), dtype=mx.float32, key=mx.random.key(7))
    row_scales = mx.exp(mx.linspace(-2.0, 2.0, 512))[:, None]
    G = G * row_scales
    G = G.at[511, :].multiply(0.0)
    mx.eval(G)

    U_muon = newton_schulz_5(G).astype(mx.float32)
    U_aurora = aurora_polar_2d(G, pp_iterations=3, pp_beta=0.5, use_cans12=True)
    mx.eval(U_muon, U_aurora)

    assert not bool(mx.any(mx.isnan(U_aurora)).item()), "Aurora produced NaN on zero row!"
    assert float(mx.max(mx.abs(U_aurora[511, :])).item()) == 0.0, "Zero row leaked!"

    rn_muon = mx.sqrt(mx.sum(U_muon[:511] ** 2, axis=1))
    rn_aurora = mx.sqrt(mx.sum(U_aurora[:511] ** 2, axis=1))
    cv_muon = float((mx.std(rn_muon) / mx.mean(rn_muon)).item())
    cv_aurora = float((mx.std(rn_aurora) / mx.mean(rn_aurora)).item())
    assert cv_aurora < cv_muon * 0.4, f"Aurora did not equalize row norms: cv_aurora={cv_aurora:.4f} vs cv_muon={cv_muon:.4f}"


def test_rail_safe_isolation_and_memory_audit():
    rail_idx = 255
    weights = {
        "blocks.0.mlp.gate.weight": mx.random.normal((512, 256), dtype=mx.bfloat16, key=mx.random.key(1)) * 0.02,
        "blocks.0.mlp.down.weight": mx.random.normal((256, 512), dtype=mx.bfloat16, key=mx.random.key(2)) * 0.02,
        "blocks.0.attn_norm.weight": mx.ones((256,), dtype=mx.bfloat16),
    }
    weights["blocks.0.mlp.gate.weight"][:, rail_idx] = mx.array(32.0, dtype=mx.bfloat16)
    weights["blocks.0.mlp.down.weight"][rail_idx, :] = mx.array(32.0, dtype=mx.bfloat16)
    mx.eval(weights)

    opt = SparseTileAuroraMLX(weights, lr_aurora=1e-2, lr_adam=1e-3, k_frac=0.25, rail_idx=rail_idx)
    grads = {k: mx.random.normal(v.shape, dtype=mx.bfloat16, key=mx.random.key(10 + i)) * 0.05 for i, (k, v) in enumerate(weights.items())}
    grads["blocks.0.mlp.gate.weight"] = grads["blocks.0.mlp.gate.weight"].at[:, rail_idx].multiply(0.0)
    grads["blocks.0.mlp.down.weight"] = grads["blocks.0.mlp.down.weight"].at[rail_idx, :].multiply(0.0)
    mx.eval(grads)

    w_after = opt.step(weights, grads, lr_scale=1.0)
    mx.eval(w_after)

    gate_drift = float(mx.max(mx.abs(w_after["blocks.0.mlp.gate.weight"][:, rail_idx].astype(mx.float32) - 32.0)).item())
    down_drift = float(mx.max(mx.abs(w_after["blocks.0.mlp.down.weight"][rail_idx, :].astype(mx.float32) - 32.0)).item())
    assert gate_drift == 0.0 and down_drift == 0.0, f"Rail drifted: gate={gate_drift}, down={down_drift}"

    audit = opt.memory_audit(w_after)
    assert 2.500 <= audit["bytes_per_body_param"] <= 2.502, f"Unexpected footprint: {audit}"


def test_mlx_module_training_convergence():
    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Linear(128, 256, bias=False)
            self.w2 = nn.Linear(256, 128, bias=False)

        def __call__(self, x):
            return self.w2(nn.silu(self.w1(x)))

    model = TinyMLP()
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    opt = SparseTileAuroraMLX(model, lr_aurora=2e-2, k_frac=0.5, use_aurora=True)
    x = mx.random.normal((16, 128), dtype=mx.bfloat16, key=mx.random.key(42))
    y = mx.random.normal((16, 128), dtype=mx.bfloat16, key=mx.random.key(43))

    def loss_fn(m):
        pred = m(x)
        return mx.mean((pred - y).astype(mx.float32) ** 2)

    vg = nn.value_and_grad(model, loss_fn)
    losses = []
    for _ in range(30):
        loss, grads = vg(model)
        opt.update(model, grads)
        mx.eval(loss, model.parameters())
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.5, f"Loss did not drop cleanly: {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert opt.coverage_pct() == 100.0, f"Expected 100% tile coverage, got {opt.coverage_pct()}%"


if __name__ == "__main__":
    test_sq4_unbiasedness()
    test_stochastic_bf16_unbiasedness()
    test_aurora_row_uniformity_and_zero_row_safety()
    test_rail_safe_isolation_and_memory_audit()
    test_mlx_module_training_convergence()
    print("ALL MLX TESTS PASSED!")
