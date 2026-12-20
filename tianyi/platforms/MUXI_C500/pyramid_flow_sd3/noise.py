"""Reproduce the A100 Box-Muller transform for C500 sampling."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from tianyi.platforms.MUXI_C500._philox import philox_counters


@lru_cache
def trig_table(name):
    table = Path("/assets/a100-trig.npz")
    if not table.is_file():
        table = Path("/workspace/outputs/a100-trig.npz")
    with np.load(table) as tables:
        angles, values = np.cumsum(tables[name], axis=1, dtype=np.int32)
    return angles, values.view(np.float32)


def fma(a, b, c):
    return (np.asarray(a, np.float64) * np.asarray(b, np.float64) + c).astype(
        np.float32
    )


def radius(uniform):
    # Split log(u) into an exponent and a polynomial near 1, rounding each FMA once.
    bits = uniform.view(np.int32)
    exponent = (bits - 0x3F2AAAAB) & -0x800000
    y = (bits - exponent).view(np.float32) - np.float32(1)
    coefficients = np.array(
        [
            0xBE055027,
            0x3E1039F6,
            0xBDF8CDCC,
            0x3E0F2955,
            0xBE2AD8B9,
            0x3E4CED0B,
            0xBE7FFF22,
            0x3EAAAA78,
            0xBF000000,
        ],
        dtype=np.uint32,
    ).view(np.float32)
    p = coefficients[0]
    for term in coefficients[1:]:
        p = fma(p, y, term)
    log_u = fma(exponent >> 23, np.float32(np.log(2)), fma(p * y, y, y))
    return np.sqrt(-2 * log_u)


def normal(seed, count, *, start_offset=0, positive_zero=False):
    # Each A100 thread produces four values before advancing its Philox counter.
    lanes = min(count, 108 * 2048)
    stride = (lanes + 255) // 256 * 256
    scale = np.float32(2**-32)
    turn = np.float32(2 * np.pi * scale)
    output = []
    for offset in range(0, (count + stride - 1) // stride, 4):
        words = philox_counters(seed, start_offset + offset, lanes)
        for x, y in (words[:2], words[2:]):
            uniform = x.astype(np.float32) * scale + np.float32(scale / 2)
            angle = fma(y.astype(np.float32), turn, turn / 2)
            magnitude = radius(uniform)
            if positive_zero:
                # A uniform rounded to 1 gives a positive zero radius on CUDA.
                magnitude = np.abs(magnitude)
            for name in ("sin", "cos"):
                positions, values = trig_table(name)
                indices = np.searchsorted(positions, angle.view(np.int32), side="right")
                output.append(magnitude * values[indices - 1])
                if len(output) * stride >= count:
                    return np.concatenate(output)[:count]
