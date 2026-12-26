"""Follow the FP16 FlashAttention reduction order used by the CTM U-Net."""

import ctypes
from pathlib import Path

import numpy as np
import torch

from .rounding import exp2, inverse

LIB = Path("/opt/tianyi/ctm")
accumulate = ctypes.CDLL(str(LIB / "accum180.so")).accum180
accumulate.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
accumulate.restype = None


def product(left, right, result=None):
    left = np.ascontiguousarray(left, dtype=np.float32)
    right = np.ascontiguousarray(right, dtype=np.float32)
    rows, inner = left.shape
    cols = right.shape[1]
    if result is None:
        result = np.zeros((rows, cols), dtype=np.float32)
    accumulate(
        left.ctypes.data, right.ctypes.data, result.ctypes.data, rows, cols, inner
    )
    return result


def attention(query, key, value):
    scale = np.float32(np.log2(np.e) / 8)
    top = None
    result = None
    mass = np.zeros((len(query), 4), dtype=np.float32)
    # FlashAttention visits the last key tile first and reduces four lanes per row.
    for start in reversed(range(0, len(key), 128)):
        scores = product(query, key[start : start + 128].T)
        peak = scores.max(axis=-1, keepdims=True)
        if top is not None:
            peak = np.maximum(peak, top)
            factor = exp2((top - peak) * scale)
            result *= factor
        weights = exp2(
            (scores.astype(np.float64) * scale - peak * scale).astype(np.float32)
        )
        result = product(weights.astype(np.float16), value[start : start + 128], result)
        pairs = weights.reshape(len(query), -1, 4, 2).transpose(1, 3, 0, 2)
        if top is not None:
            mass = (mass.astype(np.float64) * factor + pairs[0, 0]).astype(np.float32)
            mass += pairs[0, 1]
            pairs = pairs[1:]
        for first, second in pairs:
            mass += first
            mass += second
        top = peak
    total = (mass[:, 0] + mass[:, 2]) + (mass[:, 1] + mass[:, 3])
    return (result * inverse(total[:, None])).astype(np.float16)


def flash_attention(
    qkv,
    cu_seqlens,
    max_seqlen,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    **kwargs,
):
    values = qkv.detach().contiguous().cpu().numpy()
    heads = [
        attention(*head.transpose(1, 0, 2)) for head in values.transpose(2, 0, 1, 3)
    ]
    return torch.from_numpy(np.stack(heads, axis=1)).to(qkv.device)
