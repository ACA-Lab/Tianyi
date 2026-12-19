"""Winograd F(4,3) for the two grouped convolutions at 8 × 8."""

import numpy as np
import torch


def transform_input(x, axis):
    a, b, c, d, e, f = np.moveaxis(x, axis, 0)
    return np.stack(
        [
            0.25 * a - 1.25 * c + e,
            e - 0.25 * c + (d - 0.25 * b),
            e - 0.25 * c - (d - 0.25 * b),
            e - c + 0.5 * (d - b),
            e - c - 0.5 * (d - b),
            0.25 * b - 1.25 * d + f,
        ],
        axis,
    )


def transform_kernel(weight, axis):
    a, b, c = np.moveaxis(weight, axis, 0)
    return np.stack(
        [a, a + c + b, a + c - b, a + 0.25 * c + 0.5 * b, a + 0.25 * c - 0.5 * b, c],
        axis,
    )


def inverse(tiles, axis):
    a, d, e, b, c, last = np.moveaxis(tiles, axis, 0)
    scale = np.float32(2 / 3)

    def scaled_add(x, factor, y):
        return (x.astype(np.float64) * factor + y).astype(np.float32)

    diff = scaled_add(c, -scale, b * scale)
    total = scaled_add(b, -scale, -c * scale)
    if axis == -2:
        middle = d * scale - e * scale
        first = (4 * a + d * scale) + e * scale
        third = d * scale + e * scale
    else:
        middle = scaled_add(e, -scale, d * scale)
        first = scaled_add(e, scale, d * scale + 4 * a)
        third = scaled_add(e, scale, d * scale)
    return np.stack(
        [
            first + 4 * total,
            middle - 2 * diff,
            third + total,
            middle - 0.5 * diff + last,
        ],
        axis,
    )


def convolve(x, weight):
    image = x.cpu().float().numpy().reshape(96, 16, 8, 8)
    padded = np.pad(image, ((0, 0), (0, 0), (1, 1), (1, 1)))
    tiles = np.lib.stride_tricks.sliding_window_view(padded, (6, 6), axis=(2, 3))[
        :, :, ::4, ::4
    ]
    filters = weight.cpu().float().numpy().reshape(96, 16, 16, 3, 3)
    for axis in (-2, -1):
        tiles = transform_input(tiles, axis)
        filters = transform_kernel(filters, axis)

    # Each four-channel reduction rounds the fused products to FP32.
    result = 0
    for start in range(0, 16, 4):
        partial = 0
        for i in range(start, start + 4):
            product = (
                tiles[:, None, i].astype(np.float64) * filters[:, :, i, None, None]
            )
            partial = (product + partial).astype(np.float32)
        result = result + partial
    output = inverse(inverse(result, -2), -1)
    return torch.from_numpy(output.transpose(0, 1, 2, 4, 3, 5).reshape(1, 1536, 8, 8))
