"""Normalize singleton QKV strides for Cambricon Transformer Engine."""

import torch


def normalize_qkv(q, k, v):
    tensors = (q, k, v)
    if any(
        tensor.shape != q.shape
        or tensor.dtype != q.dtype
        or tensor.device != q.device
        or tensor.storage_offset() != 0
        or tensor.stride(-1) != 1
        or not tensor.is_contiguous()
        for tensor in tensors
    ):
        return tensors
    stride = torch.empty(q.shape, device="meta").stride()
    if any(
        size != 1 and actual != expected
        for tensor in tensors
        for size, actual, expected in zip(q.shape, tensor.stride(), stride, strict=True)
    ):
        return tensors
    if all(tensor.stride() == stride for tensor in tensors):
        return tensors
    return tuple(tensor.as_strided(q.shape, stride) for tensor in tensors)
