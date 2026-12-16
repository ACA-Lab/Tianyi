"""Reproduce the FP16 noise stream used by KREA's Euler ancestral sampler."""

import ctypes

import numpy as np

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_pair

log2f = ctypes.CDLL("libm.so.6").log2f
log2f.argtypes = [ctypes.c_float]
log2f.restype = ctypes.c_float


def sine(words):
    # Round the quarter turn down to FP32 before reflecting odd quadrants.
    step = np.float32(2 * np.pi / (1 << 32))
    phase = ((words.astype(np.float32).astype(np.float64) + 0.5) * float(step)).astype(
        np.float32
    )
    turns = phase.astype(np.float64) * float(np.float32(2 / np.pi))
    rounded = turns.astype(np.float32)
    rounded = np.where(rounded > turns, np.nextafter(rounded, np.float32(0)), rounded)
    unit = 1 << 23
    index = (rounded * unit).astype(np.int64)
    fraction = np.where(index & unit, ~index, index) & (unit - 1)
    angle = fraction * np.pi / (2 * unit)
    sign = np.where(index & (2 * unit), -1.0, 1.0)

    # The first interval uses a separate cubic near zero.
    width = np.pi / 128
    center = (np.floor(angle / width) + 0.5) * width
    z = angle - center
    correction = (z**3 - 0.75 * (width / 2) ** 2 * z) * np.cos(center) / 6
    c = np.sqrt(3.0) / 2
    t = (1 + c) * (angle / width) - c
    first = width**3 * (4 * t**3 - 3 * t) / (24 * (1 + c) ** 3)
    return ((np.sin(angle) + np.where(angle < width, first, correction)) * sign).astype(
        np.float32
    )


def draw(seed, index, size):
    if index == 0:
        return normal_noise(seed, size)[0].astype(np.float16)
    x, y = philox_pair(seed, index, size)
    uniform = (x.astype(np.float32) + np.float32(0.5)) * np.float32(2**-32)
    # Match the scalar FP32 logarithm used for the scheduler draws.
    logs = np.fromiter((log2f(float(v)) for v in uniform), dtype=np.float32, count=size)
    radius = np.sqrt(-2 * logs * np.float32(np.log(2)))
    return (sine(y) * radius).astype(np.float16)
