"""PyTorch3D CPU operators used for single-view point projection."""

import ctypes
from pathlib import Path

import torch

MAX_UINT = (1 << 32) - 1
EPS = 1e-6
_lib = ctypes.CDLL(str(Path(__file__).with_name("points.so")))
_lib.raster.restype = _lib.composite.restype = None


def _ptr(tensor):
    return ctypes.c_void_p(tensor.data_ptr())


def rasterize_points(
    points, first, count, image_size, radius, k, bin_size, max_points_per_bin
):
    height, width = image_size
    if height != width or first.tolist() != [0] or count.tolist() != [len(points)]:
        raise ValueError("Expected one point cloud and a square projection")
    if (
        points.shape != (len(points), 3)
        or radius.shape != (len(points),)
        or points.dtype != torch.float32
        or radius.dtype != torch.float32
        or not points.is_cpu
        or not radius.is_cpu
        or not 0 < k <= 10
        or not torch.isfinite(points).all()
        or not ((radius > 0) & (radius < 1)).all()
    ):
        raise ValueError("Invalid CPU point positions, radii or points per pixel")
    points, radius = points.contiguous(), radius.contiguous()
    shape = (1, height, width, k)
    indices = torch.full(shape, -1, dtype=torch.int32)
    depth = torch.full(shape, -1.0, dtype=torch.float32)
    distances = torch.full_like(depth, -1.0)
    _lib.raster(
        _ptr(points),
        _ptr(radius),
        len(points),
        width,
        k,
        _ptr(indices),
        _ptr(depth),
        _ptr(distances),
    )
    return indices, depth, distances


def accum_alphacomposite(features, alphas, indices):
    batch, k, height, width = indices.shape
    channels, count = features.shape
    if (
        batch != 1
        or not 0 < k <= 10
        or indices.shape != alphas.shape
        or indices.dtype != torch.int64
        or features.dtype != torch.float32
        or alphas.dtype != torch.float32
        or not all(t.is_cpu for t in (features, alphas, indices))
        or indices.min() < -1
        or indices.max() >= count
    ):
        raise ValueError("Invalid CPU point features, alpha weights or indices")
    features, alphas, indices = (t.contiguous() for t in (features, alphas, indices))
    output = features.new_zeros((1, channels, height, width))
    _lib.composite(
        _ptr(features),
        _ptr(alphas),
        _ptr(indices),
        count,
        channels,
        height * width,
        k,
        _ptr(output),
    )
    return output
