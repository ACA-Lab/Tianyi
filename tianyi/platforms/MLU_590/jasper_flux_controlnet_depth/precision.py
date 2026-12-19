"""BF16 rounding boundaries for the Jasper FLUX depth ControlNet."""

import math
from functools import partial

import torch
from torch.nn import functional as F

# (rows, input width, output width) -> reduction width
FLUX_SPLITS = {(512, 12288, 3072): 6144, (1536, 15360, 3072): 7680}
CLIP_AND_OUTPUT_SPLITS = {(77, 3072, 768): 512, (1024, 3072, 64): 640}


def convolution(layer, x):
    values = layer._conv_forward(x, layer.weight, None)
    return values + layer.bias.view(1, -1, 1, 1)


def group_norm(layer, x):
    batch, channels = x.shape[:2]
    groups = layer.num_groups
    grouped = x.float().reshape(batch, groups, -1)
    mean = grouped.mean(-1, keepdim=True)
    variance = (grouped - mean).square().mean(-1, keepdim=True)
    # The reference stores both statistics in BF16 before the affine step.
    inv = torch.rsqrt(variance + layer.eps).bfloat16().float()
    scale = inv * layer.weight.float().reshape(1, groups, channels // groups)
    bias = layer.bias.float().reshape(1, groups, channels // groups)
    offset = bias - mean.bfloat16().float() * scale
    shape = (batch, channels) + (1,) * (x.ndim - 2)
    return torch.addcmul(
        offset.reshape(shape), x.float(), scale.reshape(shape)
    ).bfloat16()


def t5_projection(layer, width, x):
    total = None
    for values, weight in zip(
        x.split(width, -1), layer.weight.split(width, -1), strict=True
    ):
        part = F.linear(values.float(), weight.float())
        total = (part if total is None else total.float() + part).bfloat16()
    return total


def projection(layer, forward, x):
    key = (x.numel() // layer.in_features, layer.in_features, layer.out_features)
    if key in CLIP_AND_OUTPUT_SPLITS:
        width = CLIP_AND_OUTPUT_SPLITS[key]
        parts = zip(x.split(width, -1), layer.weight.split(width, -1), strict=True)
        return sum(F.linear(a, b).float() for a, b in parts).bfloat16() + layer.bias
    if key in FLUX_SPLITS:
        width = FLUX_SPLITS[key]
        left, right = x.split(width, -1)
        first, second = layer.weight.split(width, -1)
        total = F.linear(left, first).float() + F.linear(right.float(), second.float())
        return (total + layer.bias.float()).bfloat16()
    return forward(x)


def install(pipe):
    for layer in pipe.vae.modules():
        if isinstance(layer, torch.nn.Conv2d) and layer.bias is not None:
            layer.forward = partial(convolution, layer)
        elif isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer)

    for layer in pipe.text_encoder_2.modules():
        if isinstance(layer, torch.nn.Linear) and layer.out_features == 4096:
            width = {4096: 1408, 10240: 3456}[layer.in_features]
            layer.forward = partial(t5_projection, layer, width)

    shapes = {key[1:] for key in FLUX_SPLITS | CLIP_AND_OUTPUT_SPLITS}
    for model in (pipe.transformer, pipe.controlnet, pipe.text_encoder):
        for layer in model.modules():
            if (
                isinstance(layer, torch.nn.Linear)
                and (layer.in_features, layer.out_features) in shapes
            ):
                layer.forward = partial(projection, layer, layer.forward)


def depth_attention(query, key, value):
    # Visit 64 keys at a time in the order used by the A100 attention kernel.
    scale = (1 / math.sqrt(128)) * math.log2(math.e)
    query = query.float()
    peak = denominator = numerator = None
    for start in reversed(range(0, key.size(-2), 64)):
        block = slice(start, start + 64)
        logits = query @ key[..., block, :].float().transpose(-1, -2)
        maximum = logits.amax(-1, keepdim=True)
        if peak is not None:
            maximum = torch.maximum(maximum, peak)
            factor = torch.exp2((peak - maximum) * scale)
        weights = torch.exp2((logits - maximum) * scale)
        mass = weights.sum(-1, keepdim=True)
        weighted = weights.bfloat16().float() @ value[..., block, :].float()
        if peak is not None:
            mass = denominator * factor + mass
            weighted = numerator * factor + weighted
        peak, denominator, numerator = maximum, mass, weighted
    return (numerator / denominator).bfloat16()


def attention(
    native,
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    if (
        query.shape == key.shape == value.shape == (1, 24, 1536, 128)
        and query.dtype == key.dtype == value.dtype == torch.bfloat16
        and query.device.type == "mlu"
        and attn_mask is None
        and not dropout_p
        and not is_causal
        and scale is None
        and not enable_gqa
    ):
        return depth_attention(query, key, value)
    return native(
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )
