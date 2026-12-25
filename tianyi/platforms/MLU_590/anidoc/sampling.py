"""CoTracker resampling and the CLIP attention reduction used by AniDoc."""

import ctypes
from functools import lru_cache

import torch
from torch.nn.functional import softmax


@lru_cache(maxsize=1)
def kernels():
    ops = ctypes.CDLL("/opt/tianyi/anidoc/sampling.so")
    for fn, pointers, sizes in (
        (ops.sample_border, 3, 7),
        (ops.resize_frames, 2, 5),
        (ops.clip_softmax, 2, 2),
    ):
        fn.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int] * sizes
        fn.restype = None
    return ops


def resize_video(frames, size):
    if frames.dtype != torch.float32 or min(size) < 2:
        raise ValueError("CoTracker requires FP32 frames and a nondegenerate grid")
    x = frames.detach().cpu().contiguous()
    n, c, h, w = x.shape
    result = x.new_empty((n, c, *size))
    kernels().resize_frames(x.data_ptr(), result.data_ptr(), n * c, h, w, *size)
    return result.to(frames.device)


def sample_border(features, coordinates):
    x = features.detach().cpu().contiguous()
    grid = coordinates.detach().cpu().contiguous()
    n, c = x.shape[:2]
    dims = x.ndim - 2
    if dims not in (2, 3) or grid.shape[0] != n or grid.shape[-1] != dims:
        raise ValueError(
            "The grid must describe one set of coordinates per feature map"
        )
    if x.dtype != torch.float32 or grid.dtype != x.dtype:
        raise TypeError("CoTracker uses FP32 features and coordinates")
    depth = x.shape[2] if dims == 3 else 1
    result = x.new_empty((n, c, *grid.shape[1:-1]))
    kernels().sample_border(
        x.data_ptr(),
        grid.data_ptr(),
        result.data_ptr(),
        n,
        c,
        depth,
        *x.shape[-2:],
        dims,
        grid.numel() // (n * dims),
    )
    return result.to(features.device)


def clip_softmax(input, dim=None, _stacklevel=3, dtype=None):
    if dim != -1 or dtype is not None or input.dtype != torch.float16:
        return softmax(input, dim, _stacklevel, dtype)
    x = input.detach().cpu().contiguous()
    result = torch.empty_like(x)
    width = x.shape[-1]
    kernels().clip_softmax(x.data_ptr(), result.data_ptr(), x.numel() // width, width)
    return result.to(input.device)
