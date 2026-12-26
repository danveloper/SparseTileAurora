#!/usr/bin/env python3
"""Apple Silicon MLX benchmark: Dense vs SparseTileAurora across 150M / 1B / 3B Transformer blocks."""

from __future__ import annotations

import argparse
import time

import mlx.core as mx

from sparse_tile_aurora.mlx import SparseTileAuroraMLX


def bench_width(label: str, d_model: int, d_mlp: int, n_layers_proj: int, iters: int = 8) -> None:
    w = {
        "blocks.0.attention.wq.weight": mx.random.normal((d_model, d_model), dtype=mx.bfloat16) * 0.02,
        "blocks.0.attention.wkv.weight": mx.random.normal((d_model // 4, d_model), dtype=mx.bfloat16) * 0.02,
        "blocks.0.attention.wo.weight": mx.random.normal((d_model, d_model), dtype=mx.bfloat16) * 0.02,
        "blocks.0.mlp.gate.weight": mx.random.normal((d_mlp, d_model), dtype=mx.bfloat16) * 0.02,
        "blocks.0.mlp.up.weight": mx.random.normal((d_mlp, d_model), dtype=mx.bfloat16) * 0.02,
        "blocks.0.mlp.down.weight": mx.random.normal((d_model, d_mlp), dtype=mx.bfloat16) * 0.02,
    }
    g = {k: mx.random.normal(v.shape, dtype=mx.bfloat16) * 0.05 for k, v in w.items()}
    mx.eval(w, g)

    opt_dense = SparseTileAuroraMLX(w, lr_aurora=2e-3, k_frac=1.0, use_aurora=True)
    opt_sparse = SparseTileAuroraMLX(w, lr_aurora=2e-3, k_frac=0.25, use_aurora=True)

    # Warmup compiled Metal graphs
    wd = opt_dense.step(w, g)
    ws = opt_sparse.step(w, g)
    mx.eval(wd, ws)

    t0 = time.perf_counter()
    for _ in range(iters):
        wd = opt_dense.step(wd, g)
        mx.eval(wd)
    ms_dense = (time.perf_counter() - t0) * 1000.0 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        ws = opt_sparse.step(ws, g)
        mx.eval(ws)
    ms_sparse = (time.perf_counter() - t0) * 1000.0 / iters

    audit = opt_sparse.memory_audit(ws)
    adamw_mb = audit["body_params_m"] * n_layers_proj * 12.0
    sq4_mb = audit["sq4_opt_state_mb"] * n_layers_proj
    print(
        f"{label:24s} | Dense k=1.0: {ms_dense:6.2f} ms/blk ({ms_dense*n_layers_proj:6.1f} ms full) | "
        f"Sparse k=0.25: {ms_sparse:5.2f} ms/blk ({ms_sparse*n_layers_proj:5.1f} ms full) | "
        f"Speedup: {ms_dense/ms_sparse:5.2f}x | {audit['bytes_per_body_param']:.4f} B/p "
        f"(SQ4 {sq4_mb:.0f} MB vs FP32 AdamW {adamw_mb:.0f} MB)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Benchmark SparseTileAurora on Apple Silicon MLX")
    ap.add_argument("--iters", type=int, default=8)
    args = ap.parse_args()
    print("=== SparseTileAurora Apple Silicon MLX Benchmark (BF16 NS-5 Aurora, pp=2) ===")
    bench_width("150M Block (1024x3200)", 1024, 3200, n_layers_proj=12, iters=args.iters)
    bench_width("1B Block   (2048x5632)", 2048, 5632, n_layers_proj=16, iters=args.iters)
    bench_width("3B Block   (3072x8192)", 3072, 8192, n_layers_proj=24, iters=args.iters)


if __name__ == "__main__":
    main()
