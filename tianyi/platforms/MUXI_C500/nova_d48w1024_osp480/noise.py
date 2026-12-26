"""Batch the initial and DDPM noise draws for one NOVA prediction."""

import ctypes
from functools import lru_cache

import numpy as np

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import trig_table


@lru_cache
def noise_kernel():
    angles, values = trig_table("sin")
    # Expand the common angles (2**-6 to 8) for direct indexing. Smaller
    # angles are rare enough to look up in the original compressed table.
    start = angles.searchsorted((127 - 6) << 23)
    lengths = np.diff(angles[start:], append=np.int32((127 + 3) << 23))
    dense = np.repeat(values[start:], lengths)
    kernel = ctypes.CDLL("/opt/tianyi/ursa/nova.so").nova_noise
    vector = np.ctypeslib.ndpointer
    kernel.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        vector(np.int32),
        vector(np.float32),
        ctypes.c_int,
        vector(np.float32),
        vector(np.float16),
    ]
    kernel.restype = None
    return kernel, angles, values, start, dense


def noise_batch(seed, offset, steps, shape):
    kernel, angles, values, start, dense = noise_kernel()
    batch = np.empty((steps + 1, *shape), dtype=np.float16)
    kernel(seed, offset, len(batch), batch[0].size, angles, values, start, dense, batch)
    return batch
