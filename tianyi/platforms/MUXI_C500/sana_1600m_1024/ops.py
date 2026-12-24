"""C500 projections and A100 rounding for the 1024px SANA transformer."""

import ctypes
from functools import lru_cache

import numpy as np
import torch

from tianyi.platforms.MUXI_C500._matmul import matmul

_lib = ctypes.CDLL("/opt/tianyi/sana-1024/ops.so")
_lib.projection.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4
_lib.projection.restype = ctypes.c_int
_lib.layer_norm.argtypes = [
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
]
_lib.layer_norm.restype = None


@lru_cache
def table(name):
    with np.load("/assets/sana.npz") as tables:
        return torch.from_numpy(tables[name])


def project(x, weight):
    weight = weight.flatten(1)
    x = x.reshape(-1, weight.size(1)).contiguous().float()
    w = weight.T.contiguous().float()
    y = x.new_empty((len(x), len(weight)))
    status = _lib.projection(
        len(x),
        x.size(1),
        len(weight),
        x.data_ptr(),
        w.data_ptr(),
        y.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"SANA projection failed with MACA status {status}")
    return y


def normalize(x):
    values = x.cpu().float().contiguous()
    output = torch.empty_like(values)
    width = values.size(-1)
    _lib.layer_norm(
        values.numel() // width,
        values.data_ptr(),
        output.data_ptr(),
        width,
        table("rsqrt").data_ptr(),
    )
    return output.bfloat16().to(x.device)


def exp2(x):
    values = x.contiguous().numpy()
    result = np.exp2(values.astype(np.float64)).astype(np.float32)
    bits = np.clip(-values, np.float32(2**-26), np.float32(125)).view(np.int32)
    offsets = table("ex2").numpy()[bits - (101 << 23)]
    result.view(np.int32)[:] += np.where(
        (values <= -(2**-26)) & (values >= -125), offsets, 0
    )
    return torch.from_numpy(result)


def row_sum(probs):
    # Flash attention merges four lanes at a time within each 32-key group.
    lanes = probs.reshape(*probs.shape[:-1], -1, 4, 4, 2).transpose(-3, -2).flatten(-2)
    total = sum(lanes.unbind(-1))
    return (total[..., 0] + total[..., 1]) + (total[..., 2] + total[..., 3])


def linear(layer, x):
    y = matmul(x.flatten(0, -2), layer.weight.T)
    return (y + layer.bias.cpu().float()).bfloat16().view(*x.shape[:-1], -1)
