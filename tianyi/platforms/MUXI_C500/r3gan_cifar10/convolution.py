"""R3GAN CIFAR-10 convolution layouts for MetaX C500."""

import ctypes

import torch
import torch.nn.functional as F

from tianyi.platforms.MUXI_C500._matmul import library, matmul
from tianyi.platforms.MUXI_C500.r3gan_cifar10 import winograd

for kernel in (library.tf32_mm, library.bf16_mm, library.projection_mm):
    kernel.argtypes = library.batched_mm.argtypes
    kernel.restype = None
library.basis_mv.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 3
library.basis_mv.restype = None


def basis(layer, x):
    x = x.float().contiguous()
    weight = layer.weight.float().contiguous()
    result = x.new_empty((1, weight.size(0)))
    library.basis_mv(*weight.shape, x.data_ptr(), weight.data_ptr(), result.data_ptr())
    return result


def tf32(x):
    # Match the input rounding of the A100 convolutions in the FP32 stage.
    return ((x.contiguous().view(torch.int32) + 4096) & -8192).view(torch.float32)


def grouped(x, weight, kernel):
    height = x.size(2)
    tiles = F.unfold(x, 3, padding=1).view(96, 16, 9, -1)
    tiles = tiles.permute(0, 3, 2, 1).reshape(96, height * height, 144)
    filters = weight.reshape(96, 16, 16, 9).transpose(-2, -1).reshape(96, 16, 144)
    output = matmul(tiles, filters.transpose(1, 2), kernel=kernel)
    return output.transpose(1, 2).reshape(1, 1536, height, height).contiguous()


def pointwise(x, weight, kernel, parts=1, interleave=False):
    height = x.size(2)
    pixels = x.movedim(1, -1).reshape(height * height, -1)
    matrix = weight.flatten(1).T
    if interleave:
        order = torch.arange(x.size(1)).view(-1, 2, 32).transpose(0, 1).flatten()
        pixels = pixels[:, order]
        matrix = matrix[order]
    output = sum(
        matmul(a, b, kernel=kernel)
        for a, b in zip(pixels.chunk(parts, 1), matrix.chunk(parts, 0))
    )
    return output.T.reshape(1, -1, height, height).contiguous()


def first_conv(layer, x):
    inputs, weight = tf32(x), tf32(layer.weight)
    if layer.groups == 96:
        return grouped(inputs, weight, library.tf32_mm)
    parts = 8 if x.size(1) == 1536 else 1
    return pointwise(inputs, weight, library.tf32_mm, parts)


def residual_conv(layer, x):
    weight = layer.weight.to(x.dtype)
    size = x.size(2)
    if layer.groups == 96:
        if size == 8:
            y = winograd.convolve(x, weight)
        else:
            y = grouped(x.cpu().float(), weight.cpu().float(), library.bf16_mm)
    elif size == 8 and x.size(1) == 768:
        y = pointwise(x.cpu(), weight.cpu(), library.batched_mm, 2, interleave=True)
    elif size == 8 and x.size(1) == 1536:
        y = pointwise(x.cpu(), weight.cpu(), library.bf16_mm, 8)
    elif size in (16, 32) and weight.size(0) != 3:
        parts = 2 if size == 16 else 1
        y = pointwise(
            x.cpu(), weight.cpu(), library.projection_mm, parts, interleave=size == 16
        )
    else:
        y = F.conv2d(
            x.float(), weight.float(), padding=layer.padding, groups=layer.groups
        )
    return y.bfloat16().to(x.device)
