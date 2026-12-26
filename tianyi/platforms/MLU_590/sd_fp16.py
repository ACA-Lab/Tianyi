"""Preserve FP16 rounding in SD convolutions and batched CLIP projections."""

from types import MethodType

import torch

from tianyi.platforms.MLU_590.wan13b_causvid_musubi.ops import project


def convolution(layer, x):
    result = layer._conv_forward(x, layer.weight, None)
    return result + layer.bias[None, :, None, None]


def products(lhs, rhs):
    return torch.stack([project(x, y) for x, y in zip(lhs, rhs, strict=True)])


def linear(layer, inputs):
    return torch.nn.functional.linear(inputs, layer.weight) + layer.bias


def separate_linear_bias(model):
    for layer in model.modules():
        if type(layer) is torch.nn.Linear and layer.bias is not None:
            layer.forward = MethodType(linear, layer)


def separate_convolution_bias(model):
    for layer in model.modules():
        if type(layer) is torch.nn.Conv2d and layer.bias is not None:
            layer.forward = MethodType(convolution, layer)
