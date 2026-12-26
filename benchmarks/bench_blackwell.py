#!/usr/bin/env python3
"""NVIDIA Blackwell / Hopper (PyTorch + Triton) benchmark for SparseTileAurora."""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn

from sparse_tile_aurora.blackwell import HAS_TRITON, SparseTileAurora


class TransformerBlockBench(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wkv = nn.Linear(d_model, d_model // 4, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Linear(d_model, d_mlp, bias=False)
        self.up = nn.Linear(d_model, d_mlp, bias=False)
        self.down = nn.Linear(d_mlp, d_model, bias=False)


def bench_width(label: str, d_model: int, d_mlp: int, n_layers_proj: int, device: torch.device, iters: int) -> None:
    m_dense = TransformerBlockBench(d_model, d_mlp).to(device=device, dtype=torch.bfloat16)
    m_sparse = TransformerBlockBench(d_model, d_mlp).to(device=device, dtype=torch.bfloat16)

    for m in (m_dense, m_sparse):
        for p in m.parameters():
            p.grad = torch.randn_like(p) * 0.05

    opt_dense = SparseTileAurora(m_dense, lr_aurora=2e-3, k_frac=1.0, use_sq4=True, use_aurora=True)
    opt_sparse = SparseTileAurora(m_sparse, lr_aurora=2e-3, k_frac=0.25, use_sq4=True, use_aurora=True)

    # Warmup
    for _ in range(3):
        opt_dense.step()
        opt_sparse.step()
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        opt_dense.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_dense = (time.perf_counter() - t0) * 1000.0 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        opt_sparse.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_sparse = (time.perf_counter() - t0) * 1000.0 / iters

    audit = opt_sparse.memory_audit()
    print(
        f"{label:24s} | Dense k=1.0: {ms_dense:6.2f} ms/blk | Sparse k=0.25: {ms_sparse:6.2f} ms/blk | "
        f"Speedup: {ms_dense/ms_sparse:5.2f}x | {audit['bytes_per_body_param']:.4f} B/p "
        f"(SQ4 {audit['opt_state_mb']*n_layers_proj:.0f} MB)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Benchmark SparseTileAurora on Blackwell/CUDA or CPU")
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"=== SparseTileAurora PyTorch Benchmark | Device={name} | Triton={HAS_TRITON} ===")
    bench_width("150M Block (1024x3200)", 1024, 3200, n_layers_proj=12, device=dev, iters=args.iters)
    bench_width("1B Block   (2048x5632)", 2048, 5632, n_layers_proj=16, device=dev, iters=args.iters)
    if dev.type == "cuda":
        bench_width("3B Block   (3072x8192)", 3072, 8192, n_layers_proj=24, device=dev, iters=args.iters)
        bench_width("8B Block   (4096x14336)", 4096, 14336, n_layers_proj=32, device=dev, iters=args.iters)


if __name__ == "__main__":
    main()
