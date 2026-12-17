"""MLU kernels for OmniWeaving's text-to-video path."""

import math

import torch
import torch.nn.functional as F

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def initial_noise(shape, generator, device, dtype):
    # This pipeline draws a single latent per video. Advance its generator too.
    torch.randn(shape, generator=generator, device=device, dtype=dtype)
    noise, _ = normal_noise(generator.initial_seed(), math.prod(shape))
    return torch.from_numpy(noise).reshape(shape).to(dtype=dtype).to(device)


def masked_attention(query, key, value, valid):
    # Slice only queries so each block still attends to every valid key.
    output = torch.empty_like(query)
    for start in range(0, query.shape[2], 512):
        rows = slice(start, start + 512)
        keep = valid[:, None, rows, None]
        mask = keep & valid[:, None, None, :]
        block = F.scaled_dot_product_attention(query[:, :, rows], key, value, mask)
        output[:, :, rows].copy_(block.masked_fill(~keep, 0.0))
    return output
