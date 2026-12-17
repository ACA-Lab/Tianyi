"""BANG convolution and CPU projection kernels used by the FP32 tracker."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path("/opt/tianyi/chronomagic")


@lru_cache
def kernel(name, dimensions):
    library = "conv.so" if name == "run" else "tracker.so"
    op = getattr(ctypes.CDLL(str(ROOT / library)), name)
    op.argtypes = [ctypes.c_int] * dimensions + [ctypes.c_void_p] * 4
    op.restype = ctypes.c_int if name == "run" else None
    return op


def linear(x, weight, bias):
    inputs = x.cpu().contiguous()
    depth, width = weight.shape
    rows = inputs.numel() // depth
    if x.size(-1) != depth or width % 64 or bias.shape != (width,):
        raise ValueError(f"Unsupported tracker projection {x.shape} x {weight.shape}")
    if any(
        t.dtype != torch.float32 or not t.is_contiguous() or t.device.type != "cpu"
        for t in (inputs, weight, bias)
    ):
        raise ValueError("Projection requires contiguous CPU FP32 tensors")
    output = inputs.new_empty((*inputs.shape[:-1], width))
    # The 64 virtual tracks over eight frames use four partial sums per dot product.
    name = (
        "stripe" if rows == 512 and depth == 384 and width in (384, 768) else "project"
    )
    kernel(name, 3)(
        depth,
        rows,
        width,
        inputs.data_ptr(),
        weight.data_ptr(),
        bias.data_ptr(),
        output.data_ptr(),
    )
    return output.to(x.device)


def correlate(features, tracks, coords, level):
    batch, frames, channels, height, width = features.shape
    points = coords.size(2)
    if (
        batch != 1
        or channels != 128
        or width < 8
        or height < 2
        or tracks.shape != (1, frames, points, 128)
        or coords.shape != (1, frames, points, 2)
    ):
        raise ValueError("Unexpected CoTracker correlation dimensions")
    features, tracks, coords = (
        x.cpu().contiguous() for x in (features, tracks, coords)
    )
    if (
        any(x.dtype != torch.float32 for x in (features, tracks, coords))
        or not torch.isfinite(coords).all()
    ):
        raise ValueError("Expected FP32 correlation inputs and finite coordinates")
    output = features.new_empty((1, frames, points, 49))
    kernel("correlate", 5)(
        frames,
        points,
        height,
        width,
        level,
        features.data_ptr(),
        tracks.data_ptr(),
        coords.data_ptr(),
        output.data_ptr(),
    )
    return output


def tf32(x):
    return ((x.contiguous().view(torch.int32) + 4096) & -8192).view(torch.float32)


def residual(x, weight, bias):
    # The three stride-two shortcuts accumulate channels with FP32 fused multiply-add.
    inputs = x[:, :, ::2, ::2].cpu().contiguous()
    weights = weight.cpu().flatten(1).contiguous()
    out = inputs.new_zeros((len(inputs), len(weights), *inputs.shape[-2:]))
    for plane, scale in zip(inputs.unbind(1), weights.T, strict=True):
        torch.addcmul(out, plane[:, None], scale.view(1, -1, 1, 1), out=out)
    return (out + bias.cpu().view(1, -1, 1, 1)).to(x.device)


def convolution(x, weight, bias, stride):
    _, channels, height, width = x.shape
    size = weight.size(2)
    if x.device.type != "mlu" or any(
        t.dtype != torch.float32 or t.device != x.device for t in (x, weight, bias)
    ):
        raise ValueError("Expected FP32 convolution inputs on one MLU")

    def layout(tensor):
        if size == 7:
            return tf32(F.pad(tensor.permute(0, 2, 3, 1).flatten(1), (0, 1)))
        if size == 1:
            return tf32(tensor.flatten(1))
        tile = 32 if channels == 64 else 16
        return tf32(
            tensor.reshape(len(tensor), -1, tile, 3, 3)
            .permute(0, 1, 3, 4, 2)
            .flatten(1)
        )

    weights = layout(weight).contiguous()
    results = []
    for chunk in x.split(4):
        if size > 1:
            windows = (
                F.pad(chunk, (size // 2,) * 4)
                .unfold(2, size, stride)
                .unfold(3, size, stride)
            )
            inputs = windows.permute(0, 2, 3, 1, 4, 5).reshape(-1, channels, size, size)
        else:
            inputs = (
                chunk[:, :, ::stride, ::stride]
                .permute(0, 2, 3, 1)
                .reshape(-1, channels, 1, 1)
            )
        values = layout(inputs).T.contiguous()
        depth, count = values.shape
        if depth != weights.size(1):
            raise ValueError("Convolution channel layout mismatch")
        out = x.new_empty((len(weights), count))
        rc = kernel("run", 3)(
            count,
            len(weights),
            depth,
            values.data_ptr(),
            weights.data_ptr(),
            out.data_ptr(),
            torch.mlu.current_stream().mlu_stream,
        )
        if rc:
            raise RuntimeError(f"MLU convolution failed with status {rc}")
        result = (out + bias[:, None]).view(
            len(weights), len(chunk), height // stride, width // stride
        )
        results.append(result.transpose(0, 1).contiguous())
    return torch.cat(results)
