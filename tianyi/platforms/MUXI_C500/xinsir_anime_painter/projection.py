"""Compute Anime Painter's conditioning convolution in groups of eight channels."""

import numpy as np


def truncate(x, unit):
    return np.trunc(x / unit) * unit


def project(patches, weights, bias):
    total = np.zeros((len(patches), len(weights)), dtype=np.float64)
    for start in range(0, weights.shape[1], 8):
        channels = slice(start, start + 8)
        for pos in range(9):
            products = patches[:, None, channels, pos] * weights[None, :, channels, pos]
            # Align the eight products and running sum to a 26-bit significand.
            largest = np.maximum(abs(total), abs(products).max(axis=-1))
            unit = np.ldexp(1.0, np.frexp(largest)[1] - 26)
            total = truncate(total, unit) + truncate(products, unit[..., None]).sum(
                axis=-1
            )
            total = truncate(total, np.ldexp(1.0, np.frexp(total)[1] - 24))
    return total.astype(np.float16) + bias


def conditioning_conv(x, weight, bias):
    batch, channels, height, width = x.shape
    # The neutral control map repeats the same few patches across the image.
    pixels = x.transpose(0, 2, 3, 1).reshape(-1, channels)
    values, indices = np.unique(pixels, axis=0, return_inverse=True)
    indices = indices.reshape(batch, height, width)
    indices = np.pad(indices, ((0, 0), (1, 1), (1, 1)), constant_values=len(values))
    values = np.pad(values, ((0, 1), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(indices, (3, 3), axis=(1, 2))
    patches, positions = np.unique(windows.reshape(-1, 9), axis=0, return_inverse=True)
    weights = weight.reshape(len(bias), channels, 9).astype(np.float64)
    samples = values[patches].transpose(0, 2, 1).astype(np.float64)
    outputs = [
        project(samples[i : i + 64], weights, bias) for i in range(0, len(samples), 64)
    ]
    result = np.concatenate(outputs)[positions].reshape(batch, height, width, -1)
    return result.transpose(0, 3, 1, 2).copy()
