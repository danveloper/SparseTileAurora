"""Native Apple Silicon MLX implementation of SparseTileAurora."""

from sparse_tile_aurora.mlx.kernels import (
    TILE_SIZE,
    sq4_decode,
    sq4_encode,
    stochastic_round_bf16,
)
from sparse_tile_aurora.mlx.optimizer import SparseTileAuroraMLX
from sparse_tile_aurora.mlx.polar import aurora_polar_2d, newton_schulz_5, polar_cans12

__all__ = [
    "TILE_SIZE",
    "SparseTileAuroraMLX",
    "aurora_polar_2d",
    "newton_schulz_5",
    "polar_cans12",
    "sq4_encode",
    "sq4_decode",
    "stochastic_round_bf16",
]
