"""Resolve imported Transformer Engine declarations in Fixer's eager runtime."""

from fixer_ops import RMSNorm as RMSNorm
from torch import nn

Linear = nn.Linear
LayerNorm = nn.LayerNorm
LayerNormLinear = nn.Linear
GroupedLinear = nn.Linear
DotProductAttention = nn.Module


class distributed:
    CudaRNGStatesTracker = object
