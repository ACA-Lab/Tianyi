"""Keep the Wan time projections and rotary products at their original precision."""

import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from tianyi.platforms.MLU_590.wan_rotary import phases
from tianyi.platforms.MLU_590.wan_rotary_stream import streamed_rotation

rotate = streamed_rotation(fp32_output=True)


def rope_apply(x, grid_sizes, freqs):
    (grid,) = grid_sizes.tolist()
    table = phases(freqs, *grid)
    length = x.size(1)
    offset = dist.get_rank() * length
    local = table[offset : offset + length]
    # Sequence parallelism pads the last rank to the same length as its peers.
    if len(local) < length:
        local = F.pad(local, (0, 0, 0, 0, 0, length - len(local)), value=1)
    return rotate(x, local, 2048)


def fp32_linear(layer, x):
    bias = None if layer.bias is None else layer.bias.float()
    return F.linear(x.float(), layer.weight.float(), bias)


def fp32_sequence(layers, x):
    for layer in layers:
        x = fp32_linear(layer, x) if isinstance(layer, nn.Linear) else layer(x)
    return x
