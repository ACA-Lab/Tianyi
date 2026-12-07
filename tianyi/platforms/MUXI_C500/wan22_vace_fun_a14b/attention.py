"""Run full-context BF16 attention through the MACA FlashAttention library."""

from ctypes import CDLL, c_bool, c_float, c_int, c_int64, c_void_p
from math import sqrt

import torch

_FLASH = CDLL("/opt/maca/lib/libmcFlashAttn.so")
_FLASH.make_tensor4d.restype = c_void_p
_FLASH.make_tensor4d.argtypes = [c_void_p, c_int] + [c_int] * 8
_FLASH.make_contiguous_tensor3d.restype = c_void_p
_FLASH.make_contiguous_tensor3d.argtypes = [c_void_p, c_int, c_int, c_int, c_int]
_FLASH.release_tensor.argtypes = [c_void_p]
_FLASH.mha_fwd.restype = c_int
_FLASH.mha_fwd.argtypes = (
    [c_int64] * 6
    + [c_void_p] * 9
    + [c_float, c_float, c_bool, c_int, c_int, c_void_p, c_void_p]
)


def dense_attention(query, key, value):
    batch, heads, queries, head_dim = query.shape
    keys = key.shape[-2]
    # MACA uses BSND tensor descriptors and keeps log-sum-exp in FP32.
    q, k, v = (tensor.transpose(1, 2).contiguous() for tensor in (query, key, value))
    result = torch.empty_like(q)
    logsumexp = torch.empty(
        (batch, heads, queries), device=query.device, dtype=torch.float32
    )
    tensors = [
        _FLASH.make_tensor4d(tensor.data_ptr(), 1, *tensor.shape, *tensor.stride())
        for tensor in (q, k, v, result)
    ]
    stats = _FLASH.make_contiguous_tensor3d(
        logsumexp.data_ptr(), 5, batch, heads, queries
    )
    try:
        error = _FLASH.mha_fwd(
            batch,
            queries,
            heads,
            keys,
            heads,
            head_dim,
            *tensors,
            None,
            None,
            stats,
            None,
            None,
            0.0,
            1 / sqrt(head_dim),
            False,
            -1,
            -1,
            torch.cuda.current_stream().cuda_stream,
            None,
        )
        if error:
            raise RuntimeError(f"MACA FlashAttention failed with status {error}")
    finally:
        for tensor in (*tensors, stats):
            _FLASH.release_tensor(tensor)
    return result.transpose(1, 2)
