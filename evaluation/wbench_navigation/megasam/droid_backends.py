"""DROID-SLAM inference operators for the 336 × 576 tracking grid."""

import ctypes
from functools import lru_cache

import torch
from ba import ba as solve
from corr_bulk import corr_index_forward as corr_index_forward
from global_distance import distance_slab

LEVELS = [(42, 72), (21, 36), (10, 18), (5, 9)]


@torch.no_grad()
def ba(*args):
    updates = solve(*args)
    if not all(torch.isfinite(x).all() for x in updates if x is not None):
        raise ArithmeticError("Non-finite bundle adjustment update")
    return updates


@torch.no_grad()
def frame_distance(poses, disparities, intrinsics, ii, jj, beta, model):
    return torch.cat(
        [
            distance_slab(
                poses,
                disparities,
                intrinsics,
                i.contiguous(),
                j.contiguous(),
                beta,
                model,
            )
            for i, j in zip(ii.split(49), jj.split(49), strict=True)
        ]
    )


@lru_cache(maxsize=1)
def correlation_kernel():
    library = ctypes.CDLL("/opt/tianyi/wbench/libaltcorr.so")
    enqueue = library.altcorr_enqueue
    enqueue.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 3 + [ctypes.c_void_p]
    enqueue.restype = ctypes.c_int
    return enqueue


def altcorr_forward(left, right, coords, radius):
    edges = left.shape[0]
    level = LEVELS.index(tuple(right.shape[1:3]))
    if (
        radius != 3
        or not edges
        or left.shape != (edges, 42, 72, 128)
        or right.shape != (edges, *LEVELS[level], 128)
        or coords.shape != (edges, 1, 42, 72, 2)
    ):
        raise ValueError("Invalid MegaSAM correlation inputs")
    for tensor in (left, right, coords):
        if (
            tensor.device != left.device
            or tensor.device.type != "mlu"
            or tensor.dtype != torch.float32
            or not tensor.is_contiguous()
        ):
            raise ValueError("Expected contiguous FP32 tensors on the same MLU")
    if not torch.isfinite(coords).all() or coords.abs().max() > 2**20:
        raise ValueError("Correlation coordinates out of range")
    output = left.new_empty(edges, 1, 49, 42, 72)
    stream = torch.mlu.current_stream(left.device).mlu_stream
    # The kernel handles at most 64 edges in one launch.
    for start in range(0, edges, 64):
        pointers = [x[start:].data_ptr() for x in (left, right, coords, output)]
        status = correlation_kernel()(
            *pointers, level, min(64, edges - start), 1, stream
        )
        if status:
            raise RuntimeError(f"MLU correlation launch failed with status {status}")
    return (output,)
