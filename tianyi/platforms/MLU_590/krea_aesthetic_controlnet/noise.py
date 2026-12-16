"""Reproduce the FP16 noise stream used by KREA's Euler ancestral sampler."""

import ctypes

import numpy as np

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_pair, sine

log2f = ctypes.CDLL("libm.so.6").log2f
log2f.argtypes = [ctypes.c_float]
log2f.restype = ctypes.c_float


def draw(seed, index, size):
    if index == 0:
        return normal_noise(seed, size)[0].astype(np.float16)
    x, y = philox_pair(seed, index, size)
    uniform = (x.astype(np.float32) + np.float32(0.5)) * np.float32(2**-32)
    # Match the scalar FP32 logarithm used for the scheduler draws.
    logs = np.fromiter((log2f(float(v)) for v in uniform), dtype=np.float32, count=size)
    radius = np.sqrt(-2 * logs * np.float32(np.log(2)))
    return (sine(y) * radius).astype(np.float16)
