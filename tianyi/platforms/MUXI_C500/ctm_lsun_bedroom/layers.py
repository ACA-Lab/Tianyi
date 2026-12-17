"""Match CTM's A100 accumulation order for the fixed 256-pixel U-Net."""

import ctypes
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.functional import conv2d as torch_conv2d

from .rounding import rsqrt

ROOT = Path("/opt/tianyi/ctm")
PTR = ctypes.c_void_p
INT = ctypes.c_int


def kernel(library, name, types):
    fn = getattr(ctypes.CDLL(str(ROOT / library)), name)
    fn.argtypes = types
    fn.restype = None
    return fn


multiply = kernel("safe177.so", "conv", [PTR] * 3 + [INT] * 3)
fold = kernel("libfold176.so", "conv", [PTR] * 3 + [INT] * 3)
project = kernel("libctm.so", "ctm", [PTR, PTR, PTR, INT, INT, PTR])
input_conv = kernel("libfconv.so", "conv", [PTR, PTR, PTR, INT, PTR])

# Channels, spatial size, output channels and kernel size select the
# channel tile and split count. The last split leads on the deeper layers.
TILES = {
    (256, 256, 256, 3): (32, 1, False),
    (256, 128, 256, 3): (64, 1, False),
    (256, 64, 256, 3): (64, 1, False),
    (256, 64, 512, 3): (64, 1, False),
    (512, 64, 512, 3): (64, 1, False),
    (256, 64, 512, 1): (8, 1, False),
    (512, 32, 512, 3): (64, 1, False),
    (512, 32, 1536, 1): (8, 1, False),
    (512, 32, 512, 1): (8, 1, False),
    (512, 16, 512, 3): (64, 2, False),
    (512, 16, 1024, 3): (64, 2, False),
    (1024, 16, 1024, 3): (32, 4, True),
    (512, 16, 1024, 1): (8, 1, False),
    (1024, 16, 3072, 1): (8, 1, False),
    (1024, 16, 1024, 1): (32, 2, False),
    (1024, 8, 1024, 3): (32, 16, True),
    (1024, 8, 3072, 1): (32, 2, False),
    (1024, 8, 1024, 1): (8, 1, False),
    (2048, 8, 1024, 3): (32, 7, True),
    (2048, 8, 1024, 1): (8, 1, False),
    (2048, 16, 1024, 3): (32, 4, False),
    (2048, 16, 1024, 1): (32, 2, False),
    (1536, 16, 1024, 3): (32, 4, False),
    (1536, 16, 1024, 1): (32, 2, False),
    (1024, 32, 1024, 3): (32, 4, True),
    (1536, 32, 512, 3): (32, 5, True),
    (1536, 32, 512, 1): (8, 1, False),
    (1024, 32, 512, 3): (32, 3, False),
    (1024, 32, 512, 1): (8, 1, False),
    (1024, 64, 512, 3): (32, 2, False),
    (1024, 64, 512, 1): (8, 1, False),
    (768, 64, 512, 3): (32, 3, False),
    (768, 64, 512, 1): (8, 1, False),
    (512, 128, 512, 3): (64, 1, False),
    (768, 128, 256, 3): (32, 1, False),
    (768, 128, 256, 1): (8, 1, False),
    (512, 128, 256, 3): (64, 1, False),
    (512, 128, 256, 1): (8, 1, False),
    (512, 256, 256, 3): (32, 1, False),
    (512, 256, 256, 1): (8, 1, False),
}


def linear(x, weight, bias):
    rows, cols = weight.shape
    if (
        x.shape != (1, cols)
        or (rows, cols) not in {(1024, 256), (1024, 1024), (512, 1024), (256, 1024)}
        or bias is None
        or bias.shape != (rows,)
        or not x.dtype == weight.dtype == bias.dtype == torch.float32
    ):
        raise ValueError("CTM projection requires one FP32 embedding per image")
    device = x.device
    x, weight, bias = (tensor.cpu().contiguous() for tensor in (x, weight, bias))
    output = torch.empty_like(bias)
    project(
        x.data_ptr(),
        weight.data_ptr(),
        output.data_ptr(),
        *weight.shape,
        bias.data_ptr(),
    )
    return output[None].to(device)


def first_layer(x, weight, bias):
    columns = F.unfold(x.cpu().float(), 3, padding=1)[0].T.contiguous()
    filters = weight.cpu().float().reshape(256, 27).T.contiguous()
    result = torch.empty((len(columns), 256), dtype=torch.float32)
    indices = torch.arange(27, dtype=torch.int32)
    input_conv(
        columns.data_ptr(),
        filters.data_ptr(),
        result.data_ptr(),
        len(columns),
        indices.data_ptr(),
    )
    return (
        (result.half() + bias.cpu())
        .T.contiguous()
        .reshape(1, 256, 256, 256)
        .to(x.device)
    )


def matmul(left, right, operation=multiply):
    left = left.float().contiguous()
    right = right.T.float().contiguous()
    result = torch.empty((len(left), right.shape[1]), dtype=torch.float32)
    operation(
        left.data_ptr(),
        right.data_ptr(),
        result.data_ptr(),
        *result.shape,
        left.shape[1],
    )
    return result


def pack(x, tile):
    rows, channels, area = x.shape
    return (
        x.reshape(rows, channels // tile, tile, area)
        .transpose(2, 3)
        .reshape(rows, channels // tile, area * tile)
    )


def last_layer(x, weight, bias):
    def rounded(values):
        # TF32 rounds the input mantissa before accumulating in FP32.
        return ((values.contiguous().view(torch.int32) + 4096) & -8192).view(
            torch.float32
        )

    columns = F.unfold(x.cpu(), 3, padding=1)[0].T.reshape(-1, 256, 9)
    filters = F.pad(weight.cpu().reshape(3, 256, 9), (0, 0, 0, 0, 0, 29))
    left = pack(rounded(columns), 32).flatten(1)
    right = pack(rounded(filters), 32).flatten(1)
    result = matmul(left, right, fold).T.contiguous().reshape(1, 32, *x.shape[-2:])
    return (result[:, :3] + bias.cpu().view(1, 3, 1, 1)).contiguous().to(x.device)


def conv2d(x, weight, bias=None, *args, **kwargs):
    if weight.shape == (3, 256, 3, 3):
        return last_layer(x, weight, bias)
    if bias is None or not x.dtype == weight.dtype == bias.dtype == torch.float16:
        return torch_conv2d(x, weight, bias, *args, **kwargs)
    _, channels, height, width = x.shape
    if channels == 3:
        return first_layer(x, weight, bias)
    outputs, _, size, _ = weight.shape
    tile, splits, last_first = TILES[channels, height, outputs, size]
    order = list(range(splits))
    if last_first:
        order.insert(0, order.pop())
    filters = pack(weight.cpu().reshape(outputs, channels, -1), tile)
    columns = (
        F.unfold(x, size, padding=size // 2)[0]
        .T.cpu()
        .reshape(-1, channels, size * size)
    )
    parts = []
    for chunk in columns.split(4096):
        rows = pack(chunk, tile)
        total = sum(
            matmul(rows[:, i::splits].flatten(1), filters[:, i::splits].flatten(1))
            for i in order
        )
        parts.append(total.half() + bias.cpu())
    return (
        torch.cat(parts).T.reshape(1, outputs, height, width).contiguous().to(x.device)
    )


def fma(x, y, z):
    return (x.astype(np.float64) * y + z).astype(np.float32)


def group_norm(layer, x):
    groups = x.size(0) * layer.num_groups
    values = x.detach().float().cpu().numpy().reshape(groups, -1)
    # Each of 512 lanes updates its own Welford moments. Reduce warps first.
    mean = np.zeros((groups, 512), dtype=np.float32)
    m2 = np.zeros_like(mean)
    for count, row in enumerate(values.reshape(groups, -1, 512).transpose(1, 0, 2), 1):
        delta = row - mean
        mean = mean + delta / count
        m2 = fma(delta, row - mean, m2)
    mean = mean.reshape(groups, 16, 32)
    m2 = m2.reshape(mean.shape)
    for width in (32, 16):
        while width > 1:
            half = width // 2
            delta = mean[..., half:] - mean[..., :half]
            m2 = (
                m2[..., :half]
                + m2[..., half:]
                + delta * delta * np.float32(count * 0.5)
            )
            mean = mean[..., :half] + delta * np.float32(0.5)
            width = half
            count *= 2
        mean = mean.reshape(groups, -1)
        m2 = m2.reshape(groups, -1)
    inv_std = rsqrt(m2 / np.float32(count) + np.float32(layer.eps))
    weight, bias = (
        t.detach().cpu().numpy().reshape(groups, -1) for t in (layer.weight, layer.bias)
    )
    scale = weight * inv_std
    offset = bias - scale * mean
    output = fma(
        values.reshape(groups, scale.shape[1], -1),
        scale[:, :, None],
        offset[:, :, None],
    )
    return torch.from_numpy(output.reshape(x.shape)).to(x)
