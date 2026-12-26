"""NVIDIA Blackwell / Hopper (PyTorch + Triton) implementation of SparseTileAurora."""

from sparse_tile_aurora.blackwell.kernels import (
    TILE_SIZE,
    HAS_TRITON,
    sq4_decode_torch,
    sq4_encode_torch,
    stochastic_round_bf16_torch,
)
from sparse_tile_aurora.blackwell.optimizer import SparseTileAurora
from sparse_tile_aurora.blackwell.polar import (
    aurora_polar_2d,
    aurora_polar_3d,
    newton_schulz_5_2d,
    polar_cans12_2d,
)

__all__ = [
    "TILE_SIZE",
    "HAS_TRITON",
    "SparseTileAurora",
    "aurora_polar_2d",
    "aurora_polar_3d",
    "newton_schulz_5_2d",
    "polar_cans12_2d",
    "sq4_encode_torch",
    "sq4_decode_torch",
    "stochastic_round_bf16_torch",
]
