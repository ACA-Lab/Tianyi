"""LingBot's first noise draw, time projections and sequence-parallel RoPE."""

from functools import lru_cache

import torch
import torch.distributed as dist
from torch.nn import functional as F

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.wan_rotary import phases
from tianyi.platforms.MLU_590.wan_rotary_stream import streamed_rotation


def initial_noise(*shape, generator, device, dtype):
    native = torch.randn(*shape, generator=generator, device=device, dtype=dtype)
    values, _ = normal_noise(generator.initial_seed(), native.numel())
    # CUDA adds the zero mean after scaling, turning negative zero into +0.
    values += 0.0
    return torch.from_numpy(values).view_as(native).to(device)


def linear_fp32(layer, x):
    return F.linear(x, layer.weight.float(), layer.bias.float())


def project_fp32(layers, x):
    for layer in layers:
        x = linear_fp32(layer, x) if isinstance(layer, torch.nn.Linear) else layer(x)
    return x


rotate = streamed_rotation(fp32_output=True)


@lru_cache(maxsize=1)
def local_phases(freqs, grid, length, rank):
    table = phases(freqs, *grid)
    start = rank * length
    local = table[start : start + length]
    # The last rank pads the sequence with unit rotations.
    return F.pad(local, (0, 0, 0, 0, 0, length - len(local)), value=1)


def rope_apply(x, grid_sizes, freqs):
    (grid,) = grid_sizes.tolist()
    local = local_phases(freqs, tuple(grid), x.size(1), dist.get_rank())
    return rotate(x.contiguous(), local, 2048)
