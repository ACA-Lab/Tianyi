"""M002157 spconv compatibility surface (pure PyTorch, MLU reachable).

Only the attributes/classes consumed by TripoSF are provided.  Weight layout
matches spconv 2.x: ``[out_channels, kD, kH, kW, in_channels]``.
"""

from . import pytorch
from .pytorch import (
    ConvAlgo,
    SparseConv3d,
    SparseConvTensor,
    SparseInverseConv3d,
    SubMConv3d,
)

constants = type("C", (), {"SPCONV_ALLOW_TF32": False})

__all__ = [
    "pytorch",
    "ConvAlgo",
    "SparseConv3d",
    "SparseConvTensor",
    "SparseInverseConv3d",
    "SubMConv3d",
    "constants",
]
