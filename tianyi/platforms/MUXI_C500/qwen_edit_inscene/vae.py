"""Normalize one Qwen VAE image across channels on C500."""

import torch
import triton
import triton.language as tl


@triton.jit
def _normalize(
    image,
    gamma,
    output,
    pixels,
    channels: tl.constexpr,
    scale: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
):
    channel = tl.arange(0, rows)
    pixel = tl.program_id(0) * cols + tl.arange(0, cols)
    mask = (channel[:, None] < channels) & (pixel[None, :] < pixels)
    index = channel[:, None] * pixels + pixel[None, :]
    x = tl.load(image + index, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(gamma + channel, mask=channel < channels, other=0.0).to(tl.float32)

    # Match the BF16 rounding after each step of the unfused VAE normalization.
    norm = tl.sqrt(tl.sum(x * x, axis=0)).to(tl.bfloat16).to(tl.float32)
    unit = (x / tl.maximum(norm[None, :], 1e-12)).to(tl.bfloat16).to(tl.float32)
    scaled = (unit * scale).to(tl.bfloat16).to(tl.float32)
    tl.store(output + index, scaled * weight[:, None], mask=mask)


def normalize(layer, x):
    image = x.contiguous()
    output = torch.empty_like(image)
    channels = image.size(1)
    pixels = image.numel() // channels
    _normalize[(triton.cdiv(pixels, 16),)](
        image,
        layer.gamma.contiguous(),
        output,
        pixels,
        channels,
        float(layer.scale),
        triton.next_power_of_2(channels),
        16,
        num_warps=4,
    )
    return output
