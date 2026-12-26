"""CPU kernels for SpatialGen text attention and point rendering."""

import ctypes

import torch

lib = ctypes.CDLL("/opt/tianyi/spatialgen/kernels.so")
lib.layer_norm.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 5
lib.add_values.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3
lib.rasterize.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 5
lib.layer_norm.restype = lib.add_values.restype = lib.rasterize.restype = None


def layer_norm(x, layer, corrections):
    x, weight, bias = [
        t.cpu().float().contiguous() for t in (x, layer.weight, layer.bias)
    ]
    out = torch.empty_like(x)
    lib.layer_norm(
        x.numel() // 1024,
        x.data_ptr(),
        weight.data_ptr(),
        bias.data_ptr(),
        out.data_ptr(),
        corrections.ctypes.data,
    )
    return out.half()


def add_values(probs, values, out):
    probs = probs.float().contiguous()
    values = values.float().contiguous()
    out = out.contiguous()
    lib.add_values(*probs.shape, probs.data_ptr(), values.data_ptr(), out.data_ptr())
    return out


def rasterize(points, starts, sizes, image_size, radius, k, bin_size, max_points):
    h, w = image_size
    shape = (1, h, w, k)
    if (
        points.is_cuda
        or len(starts) != 1
        or points.dtype != torch.float32
        or radius.dtype != torch.float32
    ):
        raise ValueError("The CPU renderer expects one FP32 point cloud")
    points = points.contiguous()
    radius = radius.contiguous()
    indices = points.new_full(shape, -1, dtype=torch.int32)
    depth = points.new_full(shape, -1)
    distances = points.new_full(shape, -1)
    lib.rasterize(
        len(points),
        h,
        w,
        k,
        points.data_ptr(),
        radius.data_ptr(),
        indices.data_ptr(),
        depth.data_ptr(),
        distances.data_ptr(),
    )
    return indices, depth, distances
