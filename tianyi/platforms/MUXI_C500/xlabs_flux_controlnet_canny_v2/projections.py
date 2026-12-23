"""Accumulate BF16 image and control projections in A100 reduction order."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

ops = ctypes.CDLL("/opt/tianyi/xflux/canny-v2.so")
pointer = ctypes.c_void_p
ops.project.argtypes = [ctypes.c_int] * 3 + [pointer] * 3
ops.project.restype = None
ops.normalize.argtypes = [ctypes.c_int, pointer, pointer, pointer]
ops.normalize.restype = None


@lru_cache
def rsqrt_offsets():
    values = Path("/assets/ctm/rsqrt.raw").read_bytes()
    return (ctypes.c_int8 * (1 << 24)).from_buffer_copy(values)


def normalize(x):
    values = x.cpu().float().contiguous()
    output = torch.empty_like(values)
    ops.normalize(
        values.numel() // 3072,
        values.data_ptr(),
        output.data_ptr(),
        rsqrt_offsets(),
    )
    return output.bfloat16().to(x.device)


def project(x, weight):
    values = x.cpu().float().contiguous()
    matrix = weight.cpu().float().T.contiguous()
    rows = values.numel() // values.shape[-1]
    output = torch.empty(
        (*values.shape[:-1], matrix.shape[1]), dtype=torch.float32, device="cpu"
    )
    ops.project(
        rows,
        *matrix.shape,
        values.data_ptr(),
        matrix.data_ptr(),
        output.data_ptr(),
    )
    return output


def linear(layer, x):
    result = project(x, layer.weight) + layer.bias.cpu().float()
    return result.bfloat16().to(x.device)


def convolve(layer, x):
    # Flatten each 3x3 patch in HWC order and pad RGB to eight lanes.
    stride = layer.stride[0]
    patches = F.pad(x, (1, 1, 1, 1)).unfold(2, 3, stride).unfold(3, 3, stride)
    pixels = patches.permute(0, 2, 3, 4, 5, 1)
    filters = layer.weight.cpu().permute(0, 2, 3, 1)
    padding = (0, -x.shape[1] % 8)
    values = F.pad(pixels, padding).flatten(3)
    weight = F.pad(filters, padding).flatten(1)
    result = project(values, weight).bfloat16() + layer.bias.cpu()
    return result.permute(0, 3, 1, 2).contiguous()


def hint_encoder(block):
    # All positive and negative passes in a request use the same Canny image.
    @lru_cache(maxsize=1)
    def encode(condition):
        x = condition.cpu().contiguous()
        for layer in block:
            x = convolve(layer, x) if isinstance(layer, torch.nn.Conv2d) else F.silu(x)
        return x.to(condition.device)

    return encode
