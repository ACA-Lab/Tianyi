"""Sampling and sparse mesh operations shared by HY3D-Bench and UltraShape."""

import math

import numpy as np
import torch
from scipy.ndimage import maximum_filter
from torch.nn.functional import scaled_dot_product_attention

from tianyi.platforms.Ascend_910B.noise import philox_words


def _pair(x, y):
    # Round after scaling the midpoint of each bin. Rounding the input words
    # first changes the FP16 noise used by both mesh pipelines.
    uniform = ((x.astype(np.float64) + 0.5) * 2**-32).astype(np.float32)
    phase = ((y.astype(np.float64) + 0.5) * np.float32(math.tau * 2**-32)).astype(
        np.float32
    )
    radius = np.sqrt(-2 * np.log(uniform))
    return radius * np.sin(phase), radius * np.cos(phase)


def initial_noise(shape, *, generator, device, dtype):
    seed = torch.initial_seed() if generator is None else generator.initial_seed()
    count = math.prod(shape)
    threads = min(256 * math.ceil(count / 256), 108 * 2048)
    lanes = np.arange(threads, dtype=np.uint64)
    values = []
    for block in range(math.ceil(count / (4 * threads))):
        x, y, z, w = philox_words(seed, lanes, block)
        values.extend(_pair(x, y))
        values.extend(_pair(z, w))
    samples = np.concatenate(values)[:count].reshape(shape)
    return torch.from_numpy(samples).to(dtype).to(device)


def dilate(grid):
    # The decoder only tests the support of the 3 x 3 x 3 box filter.
    mask = (grid > 0).byte().cpu().numpy()
    expanded = maximum_filter(mask, size=(1, 3, 3, 3), mode="constant")
    return torch.from_numpy(expanded).to(grid)


def attention(q, k, v, query_offsets, key_offsets):
    def heads(x, start, end):
        return x[start:end].transpose(0, 1).unsqueeze(0).contiguous()

    queries = query_offsets.tolist()
    keys = key_offsets.tolist()
    outputs = []
    for i in range(1, len(queries)):
        context = scaled_dot_product_attention(
            heads(q, queries[i - 1], queries[i]),
            heads(k, keys[i - 1], keys[i]),
            heads(v, keys[i - 1], keys[i]),
        )
        outputs.append(context.squeeze(0).transpose(0, 1))
    return torch.cat(outputs)


def sparse_marching_cubes(coords, corners, iso):
    import _spmc

    vertices, faces = _spmc.mc(
        coords.contiguous().cpu().numpy(),
        corners.contiguous().cpu().numpy(),
        iso,
        False,
    )
    return torch.from_numpy(vertices), torch.from_numpy(faces)
