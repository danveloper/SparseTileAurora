# SparseTileAurora

**2.501 Bytes/param Block-Sparse Leverage-Uniform Spectral Optimizer for NVIDIA Blackwell (PyTorch / Triton) and Apple Silicon (MLX)**

[![License](https://img.shields.io/badge/License-WTFPL-blue.svg)](LICENSE)
[![Backends](https://img.shields.io/badge/Backends-Blackwell%20Triton%20%7C%20Apple%20MLX-0072B2.svg)](#quick-start)

**SparseTileAurora** combines three ideas into a single drop-in optimizer for 2D Transformer weight matrices:

1. **Block-Sparse Rectangular Tile Polar Orthogonalization (`k_frac = 0.25`):** Partitions each 2D matrix $W \in \mathbb{R}^{M \times N}$ into `64×64` tiles, selects the top-$k_r \times k_c$ active submatrix ($k^2 = 1/16$ of tiles at `k_frac = 0.25`), and runs polar orthogonalization strictly on the compacted $[k_r\!\cdot\!64, k_c\!\cdot\!64]$ submatrix — cutting orthogonalization FLOPs by **$k^3 = 64\times$** while scaling wall-clock speed super-linearly with model width.
2. **Leverage-Uniform Aurora Polar Factor (Zero-Row Safe):** For tall submatrices ($m > n$, e.g., SwiGLU `gate`/`up` or QKV projections), standard Newton-Schulz produces non-uniform row norms. Following **Aurora** (Dewulf et al., 2026), SparseTileAurora iteratively solves a diagonal row preconditioner $D$ (`pp_iterations = 2`, `pp_beta = 0.5`) so $U = \operatorname{polar}(D \cdot G)$ equalizes row norms across all active rows while keeping $U^\top U = I_n$ — with strict zero-row masking ($D_i = 0$ when $\|G_i\|_2 \le \epsilon$) so zeroed or masked rows never amplify noise or NaN. Supports both fast **BF16 Quintic Newton-Schulz-5** and exact **FP32 CANS-12** (9 Chebyshev-cubic + 3 classic NS polish steps).
3. **2.501 Bytes/Param Persistent Footprint (`SQ4` + Unbiased Stochastic BF16):**
   - **`2.000 B/param`:** BF16 weights updated in-place via **unbiased bit-level stochastic rounding** (`FP32 → BF16`, zero FP32 master copies).
   - **`0.500 B/param`:** **Branchless 4-bit Signed Quadratic (`SQ4`)** nibble-packed momentum ($s \in [-7, +7] \mapsto \operatorname{sign}(s)\,s^2 / 49$ with unbiased stochastic bracket rounding).
   - **`0.0012 B/param`:** Per-`64×64`-tile metadata (`bf16` scale + wrap-safe `uint16` wall-clock step + `uint8` visit counter).
   - **~24× smaller optimizer state than FP32 AdamW** (`353 MB` for a 1B body vs. `8.46 GB`; `1.16 GB` for a 3B body vs. `27.86 GB`).

### Sparse-Update Stability Primitives
- **2D-Coupled `ema_age` Tile Router:** Selects active row-blocks by EMA gradient RMS energy plus row starvation age, then scores column-blocks using **conditional 2D tile staleness** restricted to the chosen rows — breaking row/column phase-locking and guaranteeing **100% 2D tile coverage** at every `k_frac`.
- **`floored_wall` Logical-Visit Momentum + Lazy Weight Decay:** Uses wrap-safe elapsed step $\Delta t = (\text{step} - \text{last\_step}) \mathbin{\&} \text{0xFFFF}$ to blend wall-clock decay $\beta^{\Delta t}$ with a drift-damped floor $0.50\,\exp(-(\Delta t - 1)/\tau_{\text{drift}})$, applies exact visit-count Nesterov bias correction, and catches up decoupled weight decay $(1 - \eta\lambda)^{\Delta t}$ lazily when a tile is visited.
- **Optional Rail-Safe Affine Isolation (`rail_idx`):** For architectures reserving a residual ballast/bias channel (e.g., `rail_idx = d_model - 1`), isolates that 1D slice from polar orthogonalization and updates it with a dedicated FP32 1D AdamW state (`0.0` drift guaranteed). Defaults to `rail_idx=None` for standard Transformers.

---

## Verified Benchmarks

### 1. Live Apple Silicon MLX Optimizer Step Speed & Memory (`benchmarks/bench_mlx.py`, M3 Max, BF16 NS-5 Aurora `pp=2`)

| Transformer Block Width | Dense Aurora (`k=1.0`) | **SparseTileAurora (`k=0.25`)** | Optimizer Speedup | Footprint (`SQ4` State vs. FP32 AdamW) |
| :--- | :---: | :---: | :---: | :---: |
| **150M** (`1024×3200`, 12L proj.) | `54.40 ms/blk` (`653 ms`) | **`27.23 ms/blk`** (`327 ms`) | **`2.00×`** | `2.5012 B/p` (`73 MB` vs. `1.76 GB`) |
| **1B** (`2048×5632`, 16L proj.) | `337.36 ms/blk` (`5.40 s`) | **`34.90 ms/blk`** (`559 ms`) | **`9.67×`** | `2.5012 B/p` (`353 MB` vs. `8.46 GB`) |
| **3B** (`3072×8192`, 24L proj.) | `1015.02 ms/blk` (`24.36 s`) | **`62.01 ms/blk`** (`1.49 s`) | **`16.37×`** | `2.5012 B/p` (`1.16 GB` vs. `27.86 GB`) |

### 2. End-to-End 1B Reasoning Fine-Tune (`848K` Unseen Tokens, Exact FP32 CANS-12 Aurora, M3 Max)

| Arm | Wall Time | End-to-End `tok/s` | Unseen Val PPL (`16.56` init) | Prior-Domain PPL (`11.32` init) | STEM Retention (`17.46` init) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense Aurora (`k=1.0`)** | `1,452 s` | `584 tok/s` | `16.21` | `11.56` (`+0.24`) | `17.73` (`+0.27`) |
| **SparseTileAurora (`k=0.25`)** | **`585 s` (`2.48×` faster)** | **`1,449 tok/s`** | `16.34` | **`11.43` (`+0.11`)** | **`17.50` (`+0.04`)** |

---

## Installation

```bash
git clone https://github.com/danveloper/SparseTileAurora.git
cd SparseTileAurora

# NVIDIA Blackwell / Hopper (PyTorch + Triton)
pip install -e ".[blackwell]"

# Apple Silicon (MLX)
pip install -e ".[mlx]"
```

---

## Quick Start

### NVIDIA Blackwell / Hopper (PyTorch + Fused Triton 64×64 Tile Kernels)

```python
import torch
from sparse_tile_aurora.blackwell import SparseTileAurora

model = MyTransformer().to("cuda", dtype=torch.bfloat16)

opt = SparseTileAurora(
    model,
    lr_aurora=2e-3,          # 2D Transformer matrices
    lr_adam=1e-4,            # 1D norms, embeddings, LM head
    k_frac=0.25,             # 1/16th active tiles -> 64x fewer polar FLOPs (use 1.0 for dense)
    use_sq4=True,            # 2.501 B/param SQ4 + unbiased stochastic BF16 rounding
    use_aurora=True,         # Leverage-uniform Aurora polar factor on tall matrices
    pp_iterations=2,
    use_cans12=False,        # Fast BF16 NS-5 (set True for exact FP32 CANS-12)
    use_triton=True,         # Fused 1-CTA-per-64x64-tile Triton SM100/SM103 kernels
    rail_idx=None,           # Optional: set d_model - 1 for rail-safe affine isolation
)

for batch in loader:
    opt.zero_grad()
    loss = model(batch)
    loss.backward()
    opt.step(lr_scale=lr_mult, max_grad_norm=1.0)
```

### Apple Silicon (Native MLX Metal GPU)

```python
import mlx.core as mx
import mlx.nn as nn
from sparse_tile_aurora.mlx import SparseTileAuroraMLX

model = MyMLXTransformer()
model.set_dtype(mx.bfloat16)

opt = SparseTileAuroraMLX(
    model,
    lr_aurora=2e-3,
    lr_adam=1e-4,
    k_frac=0.25,
    use_aurora=True,
    pp_iterations=2,
    use_cans12=False,
    rail_idx=None,
)

loss_and_grad = nn.value_and_grad(model, loss_fn)
for batch in loader:
    loss, grads = loss_and_grad(model, batch)
    opt.update(model, grads, lr_scale=lr_mult, max_grad_norm=1.0)
    mx.eval(loss, model.parameters())
```

---

## Repository Layout

```text
SparseTileAurora/
├── sparse_tile_aurora/
│   ├── blackwell/
│   │   ├── kernels.py      # Fused Triton SM100/SM103 64x64 SQ4 + stochastic BF16 kernels & PyTorch fallback
│   │   ├── polar.py        # 2D & 3D-batched Aurora polar factor (BF16 NS-5 + FP32 CANS-12)
│   │   └── optimizer.py    # Drop-in SparseTileAurora PyTorch optimizer + resumable state_dict()
│   └── mlx/
│       ├── kernels.py      # Branchless SQ4 nibble packer, stochastic BF16 rounding, compiled MLX kernels
│       ├── polar.py        # MLX BF16 NS-5, FP32 CANS-12, and zero-row-safe Aurora polar factor
│       └── optimizer.py    # Drop-in SparseTileAuroraMLX optimizer for weight dicts & mlx.nn.Module
├── benchmarks/
│   ├── bench_blackwell.py  # Blackwell / CUDA (or CPU) width-scaling & memory benchmark
│   └── bench_mlx.py        # Apple Silicon MLX width-scaling & memory benchmark
├── tests/
│   ├── test_blackwell.py   # SQ4/BF16 unbiasedness, Aurora uniformity, MLX parity, Triton CUDA parity
│   └── test_mlx.py         # SQ4/BF16 unbiasedness, Aurora uniformity, rail isolation, 100% coverage & convergence
├── pyproject.toml
└── LICENSE                 # WTFPL v2
```

## Running Tests & Benchmarks

```bash
# Unit tests (MLX + PyTorch + cross-backend CANS-12 parity + Triton CUDA parity on GPU)
python3 tests/test_mlx.py
python3 tests/test_blackwell.py

# Width-scaling benchmarks
python3 benchmarks/bench_mlx.py
python3 benchmarks/bench_blackwell.py
```

## References & License

- **Aurora:** Alec Dewulf, Dhruv Pai, Li Yang, Ashley Zhang, and Ben Keigwin. *Aurora: A Leverage-Aware Spectral Optimizer* (`arXiv:2606.27715`, 2026).
- **Muon:** Keller Jordan et al. *Muon: An Optimizer for Hidden Layers in Neural Networks* (2024).

Released under **WTFPL v2** ([`LICENSE`](LICENSE)).
