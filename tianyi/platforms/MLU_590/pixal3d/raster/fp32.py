"""Round each edge expression to IEEE float32, including fused operations."""

import ctypes

import numpy as np

U32_MAX = (1 << 32) - 1

_LIBM = ctypes.CDLL("libm.so.6")
_LIBM.fmaf.argtypes = (ctypes.c_float, ctypes.c_float, ctypes.c_float)
_LIBM.fmaf.restype = ctypes.c_float


def f32(value):
    return np.float32(value)


def f32_bits(value):
    return int(np.asarray(f32(value), dtype=np.float32).view(np.uint32))


def fadd(a, b):
    return f32(f32(a) + f32(b))


def fsub(a, b):
    return f32(f32(a) - f32(b))


def fmul(a, b):
    return f32(f32(a) * f32(b))


def fdiv(a, b):
    return f32(f32(a) / f32(b))


def ffma(a, b, c):
    """Exactly rounded fused binary32 multiply-add, including subnormals."""
    return f32(
        _LIBM.fmaf(
            ctypes.c_float(float(a)), ctypes.c_float(float(b)), ctypes.c_float(float(c))
        )
    )


def fmax(a, b):
    return f32(max(f32(a), f32(b)))
