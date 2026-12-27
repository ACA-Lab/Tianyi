"""NAVA video and audio attention, noise and weight placement on Ascend 910B."""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from NAVA_FP8.fp8_linear import FP8Linear

from tianyi.platforms.Ascend_910B.noise import draw_noise
from tianyi.platforms.Ascend_910B.wan import project_umt5, split_umt5


class LatentNoise:
    def __init__(self, seed):
        self.generator = torch.Generator().manual_seed(seed)
        # UMT5-XXL initialization consumes 51,932 Philox words before the first video draw.
        self.counter = 51932 // 4

    def __call__(self, shape, *, device, dtype):
        values = draw_noise(
            shape,
            generator=self.generator,
            device=device,
            dtype=dtype,
            counter=self.counter,
        )
        self.counter += math.ceil(math.prod(shape) / (4 * 108 * 2048))
        return values


def expand_weights(model, expected):
    # Expand E4M3 on the host. FP8Linear applies the original per-row scales at runtime.
    count = 0
    for layer in model.modules():
        if isinstance(layer, FP8Linear):
            layer.weight.data = layer.weight.data.bfloat16()
            count += 1
    if count != expected:
        raise ValueError(f"Expected {expected} FP8 layers, found {count}")


@torch.autocast("npu", enabled=False)
def project(layer, inputs):
    inputs = inputs.bfloat16()
    if inputs.shape[0] == 2:
        return F.linear(inputs, layer.weight)
    return project_umt5(layer, inputs)


def split_projections(encoder):
    split_umt5(encoder, project)


@lru_cache(maxsize=4)
def rotary_tables(freqs, grid, device):
    if len(grid) == 3:
        frames, height, width = grid
        channels = freqs.shape[1]
        spatial = channels // 3
        time, rows, cols = freqs.split(
            (channels - 2 * spatial, spatial, spatial), dim=1
        )
        shape = (frames, height, width, -1)
        freqs = torch.cat(
            (
                time[:frames, None, None].expand(shape),
                rows[None, :height, None].expand(shape),
                cols[None, None, :width].expand(shape),
            ),
            dim=-1,
        ).flatten(0, 2)
    else:
        freqs = freqs[: grid[0]]
    return tuple(
        part.float().contiguous().to(device)[:, None, :]
        for part in (freqs.real, freqs.imag)
    )


def rotate(x, grid_sizes, freqs):
    cos, sin = rotary_tables(freqs, tuple(grid_sizes[0].tolist()), x.device)
    length, channels = cos.shape[0], cos.shape[-1] * 2
    tokens = x[0, :length]
    a, b = tokens[..., :channels].float().unflatten(-1, (-1, 2)).unbind(-1)
    result = (
        torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1)
        .flatten(-2)
        .bfloat16()
    )
    if channels < tokens.size(-1):
        result = torch.cat((result, tokens[..., channels:].bfloat16()), dim=-1)
    if length < x.size(1):
        result = torch.cat((result, x[0, length:].bfloat16()))
    return result.unsqueeze(0)


def flash_attention(q, k, v, k_lens=None, window_size=(-1, -1)):
    if q.size(0) != 1 or tuple(window_size) != (-1, -1):
        raise ValueError("NAVA expects one sample with full attention")
    if k_lens is not None:
        length = int(k_lens[0])
        k, v = k[:, :length], v[:, :length]
    inputs = (t.bfloat16().transpose(1, 2).contiguous() for t in (q, k, v))
    result = F.scaled_dot_product_attention(*inputs)
    return result.transpose(1, 2).contiguous().to(q.dtype)
