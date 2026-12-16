"""Prepare NOVA's mask order and groups of DDPM draws from the A100 seed."""

import ctypes
from functools import lru_cache

import numpy as np

from tianyi.platforms.MLU_590.a100_noise import load_table
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_pair


def mask_order(seed, size):
    words, _ = philox_pair(seed, 0, size)
    uniform = words.astype(np.float32) * np.float32(2**-32) + np.float32(2**-33)
    keys = uniform.astype(np.float16)
    keys[keys == 1] = 0
    return np.argsort(keys, kind="stable").reshape(1, size, 1)


@lru_cache(maxsize=1)
def sine_table():
    # One clip needs over two billion lookups. Expand the shared deltas once.
    positions, values = load_table("sin")
    return np.repeat(values, np.diff(positions, append=(127 + 3) << 23))


class NovaNoise:
    def __init__(self):
        self.sine = sine_table()
        self.draw = ctypes.CDLL("/opt/tianyi/ursa/nova_noise.so").nova_noise
        self.draw.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]

    def normals(self, seed, start, draws):
        noise = np.empty((draws, 1, 4, 60, 96), dtype=np.float32)
        if self.draw(seed, start, draws, self.sine.ctypes.data, noise.ctypes.data):
            raise ValueError("NOVA draw outside the A100 sine table")
        return noise.astype(np.float16)
