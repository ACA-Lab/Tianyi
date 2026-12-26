"""Preserve the archived FP16 GroupNorm storage and affine operations on MLU590."""

from functools import partial
from struct import pack, unpack

import torch


def group_norm(module, original, eps, dimensions, value, *, native=False):
    if value.ndim not in dimensions or value.dtype != torch.float16:
        return original(value)
    if native and value.ndim == 4:
        batch, channels, height, width = value.shape
        result, _, _ = torch.native_group_norm(
            value.contiguous(),
            module.weight,
            module.bias,
            batch,
            channels,
            height * width,
            module.num_groups,
            eps,
        )
        return result
    if value.ndim == 3:
        return affine_group_norm(module, eps, value.unsqueeze(-1)).squeeze(-1)
    return affine_group_norm(module, eps, value)


def affine_group_norm(module, eps, value):
    batch, channels, _, _ = value.shape
    groups = module.num_groups
    grouped = value.float().reshape(batch, groups, -1)
    variance, mean = torch.var_mean(grouped, dim=-1, correction=0, keepdim=True)

    # PyTorch 2.6 CUDA stores the group mean and reciprocal standard deviation in FP16.
    mean = mean.half().float()
    inv_std = torch.rsqrt(variance + eps).half().float()
    mean = mean.expand(batch, groups, channels // groups).reshape(batch, channels, 1, 1)
    inv_std = inv_std.expand(batch, groups, channels // groups).reshape(
        batch, channels, 1, 1
    )
    scale = inv_std * module.weight.float().reshape(1, channels, 1, 1)
    bias = module.bias.float().reshape(1, channels, 1, 1)
    offset = torch.addcmul(bias, -scale, mean)
    return torch.addcmul(offset, value.float(), scale).half()


def use_fp16_group_norm(model, *, dimensions=(4,), native=False):
    for module in model.modules():
        if isinstance(module, torch.nn.GroupNorm):
            eps = unpack("e", pack("e", module.eps))[0]
            module.forward = partial(
                group_norm, module, module.forward, eps, dimensions, native=native
            )


def compensated_affine(value, scale, offset):
    # Split the FP32 scale to recover the product error before rounding to FP16.
    split = 4097.0 * scale
    high = split - (split - scale)
    low = scale - high
    product = value * scale
    product_error = (value * high - product) + value * low
    result = product + offset
    delta = result - product
    sum_error = (product - (result - delta)) + (offset - delta)
    return result + (product_error + sum_error)


def centered_group_norm(module, eps, value, *, compensate=False):
    # SDXL can upcast the VAE for decoding.
    if value.dtype != torch.float16 or module.weight.dtype != torch.float16:
        return torch.nn.functional.group_norm(
            value, module.num_groups, module.weight, module.bias, module.eps
        )
    batch, channels = value.shape[:2]
    groups = module.num_groups
    grouped = value.float().reshape(batch, groups, -1)
    mean = grouped.mean(-1, keepdim=True)
    variance = ((grouped - mean) ** 2).mean(-1, keepdim=True)

    # Match the FP16 statistics used by the CUDA kernel before the FP32 affine step.
    inv_std = torch.rsqrt(variance + eps).half().float()
    scale = module.weight.float().view(1, groups, -1) * inv_std
    offset = module.bias.float().view(1, groups, -1) - scale * mean.half().float()
    x = value.float().reshape(batch, channels, -1)
    scale = scale.reshape(batch, channels, 1)
    offset = offset.reshape(batch, channels, 1)
    if compensate:
        return compensated_affine(x, scale, offset).reshape_as(value).half()
    return (x * scale + offset).reshape_as(value).half()


def use_centered_group_norm(model, *, compensate=False):
    for module in model.modules():
        if (
            isinstance(module, torch.nn.GroupNorm)
            and module.affine
            and module.weight.dtype == torch.float16
        ):
            eps = unpack("e", pack("e", module.eps))[0]
            module.forward = partial(
                centered_group_norm, module, eps, compensate=compensate
            )


def fp32_group_norm(module, value):
    grouped = value.float().reshape(value.shape[0], module.num_groups, -1)
    centered = grouped - grouped.mean(-1, keepdim=True)
    variance = (centered * centered).mean(-1, keepdim=True)
    normalized = centered * torch.rsqrt(variance + module.eps)
    shape = (1, value.shape[1]) + (1,) * (value.ndim - 2)
    weight = module.weight.float().reshape(shape)
    bias = module.bias.float().reshape(shape)
    return (normalized.reshape_as(value) * weight + bias).to(value.dtype)


def use_fp32_group_norm(model):
    for module in model.modules():
        if isinstance(module, torch.nn.GroupNorm) and module.affine:
            module.forward = partial(fp32_group_norm, module)


def layer_norm_as_group(layer, value):
    # Normalize each row as one group so CNNL stores its statistics in FP16.
    (channels,) = layer.normalized_shape
    rows = value.contiguous().view(-1, channels, 1, 1)
    output, _, _ = torch.native_group_norm(
        rows, layer.weight, layer.bias, rows.size(0), channels, 1, 1, layer.eps
    )
    return output.view_as(value)


def use_fp16_layer_norm(*models):
    for model in models:
        for layer in model.modules():
            if type(layer) is torch.nn.LayerNorm:
                layer.forward = partial(layer_norm_as_group, layer)
