"""SparseTileAurora: 2.501 B/param Block-Sparse Leverage-Uniform Spectral Optimizer.

Backends:
  - `sparse_tile_aurora.blackwell`: PyTorch + Triton SM100/SM103 Blackwell / CUDA implementation.
  - `sparse_tile_aurora.mlx`: Native Apple Silicon MLX Metal GPU implementation.
"""

__version__ = "0.1.0"

__all__ = ["__version__", "SparseTileAurora", "SparseTileAuroraMLX"]


def __getattr__(name: str):
    if name == "SparseTileAurora":
        from sparse_tile_aurora.blackwell import SparseTileAurora
        return SparseTileAurora
    if name == "SparseTileAuroraMLX":
        from sparse_tile_aurora.mlx import SparseTileAuroraMLX
        return SparseTileAuroraMLX
    raise AttributeError(f"module 'sparse_tile_aurora' has no attribute {name!r}")
