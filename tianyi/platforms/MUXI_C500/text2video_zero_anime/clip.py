"""Reproduce CLIP's A100 LayerNorm reduction over 768 channels."""

import numpy as np
import torch

from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.rounding import rsqrt
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import fma


def moments(x):
    # Each of 128 lanes reads four adjacent channels per pass.
    lanes = x.reshape(-1, 192, 4)
    mean = np.zeros((len(lanes), 128), dtype=np.float32)
    m2 = np.zeros_like(mean)
    for start in (0, 128):
        values = lanes[:, start : start + 128]
        m = mean[:, : values.shape[1]]
        v = m2[:, : values.shape[1]]
        for i in range(4):
            value = values[:, :, i]
            delta = value - m
            m[:] = fma(delta, np.float32(1 / (start // 32 + i + 1)), m)
            v[:] = fma(delta, value - m, v)

    # Merge within each warp first, then merge the four warp totals.
    counts = np.repeat(np.array([8, 8, 4, 4], dtype=np.float32), 32)
    for width in (16, 8, 4, 2, 1, 64, 32):
        left = (
            np.arange(0, 128, 32)[:, None] + np.arange(width)
            if width < 32
            else np.arange(0, width, 32)
        )
        right = left + width
        n, k = counts[left], counts[right]
        inv = 1 / (n + k)
        delta = mean[:, right] - mean[:, left]
        m2[:, left] += m2[:, right]
        m2[:, left] += delta * delta * n * (k * inv)
        mean[:, left] = fma(k * inv, mean[:, right], mean[:, left] * (n * inv))
        counts[left] += k
    return mean[:, :1], m2[:, :1] / 768


def layer_norm(layer, args, output):
    x = args[0].cpu().float().numpy().reshape(-1, 768)
    mean, variance = moments(x)
    normalized = (x - mean) * rsqrt(variance + layer.eps)
    weight = layer.weight.detach().cpu().float().numpy()
    bias = layer.bias.detach().cpu().float().numpy()
    y = torch.from_numpy(fma(normalized, weight, bias))
    return y.reshape_as(output).half().to(output.device)
