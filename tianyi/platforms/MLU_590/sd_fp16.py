"""Preserve FP16 rounding in SD convolutions and batched CLIP projections."""

import torch

from tianyi.platforms.MLU_590.wan13b_causvid_musubi.ops import project


def convolution(layer, x):
    result = layer._conv_forward(x, layer.weight, None)
    return result + layer.bias[None, :, None, None]


def products(lhs, rhs):
    return torch.stack([project(x, y) for x, y in zip(lhs, rhs, strict=True)])
