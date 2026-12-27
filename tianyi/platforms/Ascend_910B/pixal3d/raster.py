import ctypes

import torch


def uv_raster(uv, v, f, size):
    if any(t.device.type != "cpu" for t in (uv, v, f)):
        raise ValueError("Rasterization requires CPU tensors")
    if uv.dtype != torch.float32 or v.dtype != torch.float32 or f.dtype != torch.int32:
        raise TypeError("Expected FP32 positions and UVs with int32 triangle indices")
    if uv.shape != (len(v), 2) or v.shape[1:] != (3,) or f.shape[1:] != (3,):
        raise ValueError("Expected one UV per vertex and triangular faces")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError("Vertex index outside mesh")
    if not (
        torch.isfinite(uv).all()
        and torch.isfinite(v).all()
        and uv.min() >= 0
        and uv.max() <= 1
    ):
        raise ValueError("Invalid mesh positions or UV coordinates")
    uv, v, f = uv.contiguous(), v.contiguous(), f.contiguous()
    index = torch.zeros(size, size, dtype=torch.int32)
    position = torch.zeros(size, size, 3)
    lib = ctypes.CDLL("/opt/tianyi/pixal3d/uv_kernel.so")
    draw = lib.raster
    draw.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 5
    draw.restype = None
    draw(len(f), size, *[x.data_ptr() for x in (uv, v, f, index, position)])
    return index > 0, position
