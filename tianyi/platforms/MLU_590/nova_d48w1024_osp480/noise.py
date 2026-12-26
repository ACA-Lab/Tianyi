"""Prepare NOVA's mask order and groups of DDPM draws from the A100 seed."""

import numpy as np

from tianyi.platforms.MLU_590.a100_noise import load_draw, sine_table
from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_pair


def mask_order(seed, size):
    words, _ = philox_pair(seed, 0, size)
    uniform = words.astype(np.float32) * np.float32(2**-32) + np.float32(2**-33)
    keys = uniform.astype(np.float16)
    keys[keys == 1] = 0
    return np.argsort(keys, kind="stable").reshape(1, size, 1)


class NovaNoise:
    def __init__(self):
        self.sine = sine_table()
        self.draw = load_draw("nova_noise")

    def normals(self, seed, start, draws):
        noise = np.empty((draws, 1, 4, 60, 96), dtype=np.float32)
        if self.draw(seed, start, draws, self.sine.ctypes.data, noise.ctypes.data):
            raise ValueError("NOVA draw outside the A100 sine table")
        return noise.astype(np.float16)
