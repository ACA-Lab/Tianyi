"""Compute FP32 Philox normals with scalar logf and quarter-turn sine bins."""

import ctypes

import numpy as np

from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_pair, sine

logf = ctypes.CDLL("libm.so.6").logf
logf.argtypes = [ctypes.c_float]
logf.restype = ctypes.c_float


def draw_noise(seed, step, size):
    x, y = philox_pair(seed, step, size)
    uniform = (x.astype(np.float32) + np.float32(0.5)) * np.float32(2**-32)
    logs = np.fromiter((logf(float(v)) for v in uniform), np.float32, count=size)
    return np.sqrt(-2 * logs) * sine(y, integer_bins=True)
