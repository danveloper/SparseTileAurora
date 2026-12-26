"""Unit test suite for the PyTorch / Blackwell backend of SparseTileAurora."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from sparse_tile_aurora.blackwell import (
    HAS_TRITON,
    SparseTileAurora,
    aurora_polar_2d,
    aurora_polar_3d,
    newton_schulz_5_2d,
    sq4_decode_torch,
    sq4_encode_torch,
    stochastic_round_bf16_torch,
)
from sparse_tile_aurora.blackwell.kernels import (
    sparse_tile_sq4_decode_momentum,
    sparse_tile_sq4_encode_scatter,
)


def test_sq4_and_stochastic_bf16_unbiasedness():
    torch.manual_seed(0)
    x = torch.randn(64, 64, dtype=torch.float32) * 0.25
    acc = torch.zeros_like(x)
    draws = 64
    for i in range(draws):
        g = torch.Generator().manual_seed(1000 + i)
        p, s = sq4_encode_torch(x, reduce_dims=(-2, -1), generator=g)
        acc += sq4_decode_torch(p, s, expand_dims=(-2, -1))
    err = float((acc / draws - x).abs().mean().item())
    assert err < 0.015, f"SQ4 unbiasedness error too large: {err}"

    base = torch.ones(64, 64, dtype=torch.float32) + 5e-4
    acc_b = torch.zeros_like(base)
    for i in range(128):
        g = torch.Generator().manual_seed(5000 + i)
        acc_b += stochastic_round_bf16_torch(base, generator=g).float()
    est = float((acc_b / 128).mean().item())
    assert abs(est - 1.0005) < 4e-4, f"Stochastic BF16 biased: got {est}"


def test_aurora_uniformity_and_3d_parity():
    torch.manual_seed(7)
    G = torch.randn(256, 64, dtype=torch.float32)
    scales = torch.exp(torch.linspace(-2.0, 2.0, 256)).unsqueeze(1)
    G = G * scales
    G[255, :] = 0.0

    U_muon = newton_schulz_5_2d(G)
    U_2d = aurora_polar_2d(G, pp_iterations=3, pp_beta=0.5, use_cans12=True)
    U_3d = aurora_polar_3d(G.unsqueeze(0), pp_iterations=3, pp_beta=0.5, use_cans12=True)[0]

    assert not torch.isnan(U_2d).any(), "Aurora 2D produced NaN on zero row!"
    assert float(U_2d[255, :].abs().max().item()) == 0.0, "Zero row leaked!"
    assert float((U_2d - U_3d).abs().max().item()) < 1e-5, "2D and 3D Aurora polar diverged!"

    rn_m = torch.linalg.norm(U_muon[:255], dim=1)
    rn_a = torch.linalg.norm(U_2d[:255], dim=1)
    cv_m = float((rn_m.std() / rn_m.mean()).item())
    cv_a = float((rn_a.std() / rn_a.mean()).item())
    assert cv_a < cv_m * 0.4, f"Aurora did not equalize rows: cv_a={cv_a:.4f} vs cv_m={cv_m:.4f}"


def test_cross_backend_parity_with_mlx():
    try:
        import mlx.core as mx
        from sparse_tile_aurora.mlx import aurora_polar_2d as mlx_aurora_2d
    except ImportError:
        return  # Skip when running on non-Apple Linux/Blackwell hosts

    rng = np.random.default_rng(123)
    G_np = rng.standard_normal((256, 64)).astype(np.float32)
    G_np[255, :] = 0.0

    U_pt = aurora_polar_2d(torch.from_numpy(G_np), pp_iterations=2, pp_beta=0.5, use_cans12=True).numpy()
    U_mx = np.array(mlx_aurora_2d(mx.array(G_np), pp_iterations=2, pp_beta=0.5, use_cans12=True))
    max_diff = float(np.max(np.abs(U_pt - U_mx)))
    assert max_diff < 2e-5, f"PyTorch vs MLX Aurora CANS-12 parity mismatch: {max_diff}"


def test_rail_isolation_memory_audit_and_state_dict():
    class MockBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(256, 512, bias=False)
            self.mlp.down = nn.Linear(512, 256, bias=False)
            self.attn_norm = nn.LayerNorm(256)

    m = MockBlock().to(torch.bfloat16)
    rail_idx = 255
    with torch.no_grad():
        m.mlp.gate.weight[:, rail_idx] = 32.0
        m.mlp.down.weight[rail_idx, :] = 32.0

    opt = SparseTileAurora(
        m, lr_aurora=1e-2, lr_adam=1e-3, k_frac=0.25,
        use_sq4=True, use_aurora=True, rail_idx=rail_idx, compile_polar=False,
    )
    torch.manual_seed(99)
    for p in m.parameters():
        p.grad = torch.randn_like(p) * 0.05
    m.mlp.gate.weight.grad[:, rail_idx].zero_()
    m.mlp.down.weight.grad[rail_idx, :].zero_()

    opt.step(lr_scale=1.0)
    assert float((m.mlp.gate.weight[:, rail_idx].float() - 32.0).abs().max().item()) == 0.0
    assert float((m.mlp.down.weight[rail_idx, :].float() - 32.0).abs().max().item()) == 0.0

    audit = opt.memory_audit()
    assert 2.500 <= audit["bytes_per_body_param"] <= 2.502, f"Unexpected footprint: {audit}"

    sd = opt.state_dict()
    opt.load_state_dict(sd)
    assert opt.step_num == 1


def test_pytorch_module_convergence_all_modes():
    for use_sq4, k_frac in [(True, 0.5), (True, 1.0), (False, 0.5)]:
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(128, 256, bias=False),
            nn.SiLU(),
            nn.Linear(256, 128, bias=False),
        ).to(torch.bfloat16)
        opt = SparseTileAurora(
            model, lr_aurora=2e-2, k_frac=k_frac,
            use_sq4=use_sq4, use_aurora=True, compile_polar=False,
        )
        x = torch.randn(16, 128, dtype=torch.bfloat16)
        y = torch.randn(16, 128, dtype=torch.bfloat16)
        losses = []
        for _ in range(30):
            opt.zero_grad()
            loss = ((model(x) - y).float() ** 2).mean()
            loss.backward()
            opt.step(lr_scale=1.0)
            losses.append(float(loss.item()))
        assert losses[-1] < losses[0] * 0.55, f"Mode sq4={use_sq4} k={k_frac} did not converge: {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_triton_blackwell_cuda_parity():
    if not (torch.cuda.is_available() and HAS_TRITON):
        return
    dev = torch.device("cuda")
    M, N = 512, 256
    T_in, T_out = M // 64, N // 64
    torch.manual_seed(11)
    M_sq4 = torch.randint(0, 255, (T_in, T_out, 64, 32), device=dev, dtype=torch.uint8)
    S_bf16 = (torch.rand(T_in, T_out, device=dev) * 0.1).to(torch.bfloat16)
    last_step = torch.randint(0, 50, (T_in, T_out), device=dev, dtype=torch.int32)
    visits = torch.randint(0, 20, (T_in, T_out), device=dev, dtype=torch.uint8)
    idx_in = torch.tensor([0, 3], device=dev, dtype=torch.int32)
    idx_out = torch.tensor([1, 2], device=dev, dtype=torch.int32)
    dW = torch.randn(M, N, device=dev, dtype=torch.float32) * 0.05

    m1, g1, dt1, v1 = sparse_tile_sq4_decode_momentum(
        M_sq4, S_bf16, last_step, visits, idx_in, idx_out, dW, 55, 0.95, 500.0, use_triton=True
    )
    m2, g2, dt2, v2 = sparse_tile_sq4_decode_momentum(
        M_sq4, S_bf16, last_step, visits, idx_in, idx_out, dW, 55, 0.95, 500.0, use_triton=False
    )
    assert float((m1 - m2).abs().max().item()) < 1e-4
    assert float((g1 - g2).abs().max().item()) < 1e-4
    assert torch.equal(dt1, dt2) and torch.equal(v1, v2)

    W1 = torch.randn(M, N, device=dev, dtype=torch.bfloat16) * 0.02
    W2 = W1.clone()
    G_orth = torch.randn(128, 128, device=dev, dtype=torch.float32)
    sparse_tile_sq4_encode_scatter(
        W1, M_sq4.clone(), S_bf16.clone(), last_step.clone(), visits.clone(),
        idx_in, idx_out, m1, G_orth, dt1, v1, 55, 1e-3, 0.01, 1e-3, 777, 888, use_triton=True
    )
    sparse_tile_sq4_encode_scatter(
        W2, M_sq4.clone(), S_bf16.clone(), last_step.clone(), visits.clone(),
        idx_in, idx_out, m2, G_orth, dt2, v2, 55, 1e-3, 0.01, 1e-3, 777, 888, use_triton=False
    )
    assert not torch.isnan(W1).any()
    assert float((W1.float() - W2.float()).abs().mean().item()) < 2e-3


if __name__ == "__main__":
    test_sq4_and_stochastic_bf16_unbiasedness()
    test_aurora_uniformity_and_3d_parity()
    test_cross_backend_parity_with_mlx()
    test_rail_isolation_memory_audit_and_state_dict()
    test_pytorch_module_convergence_all_modes()
    test_triton_blackwell_cuda_parity()
    print("ALL BLACKWELL / PYTORCH TESTS PASSED!")
