"""Match the SD3.5 Medium attention and decoder rounding on MLU590."""

from functools import wraps
from types import MethodType
from unittest.mock import patch

import torch
import torch.nn.functional as F

SDPA = F.scaled_dot_product_attention


def attention_heads(query, key, value):
    scores = query.float() @ key.float().transpose(-2, -1)
    scores.mul_(0.125)
    width = 128
    count = scores.shape[-1] // width
    end = count * width
    blocks = scores[..., :end].unflatten(-1, (count, width))
    tail = scores[..., end:]

    # The attention kernel visits key blocks from right to left.
    maxima = blocks.amax(-1)
    if tail.shape[-1]:
        maxima = torch.cat((maxima, tail.amax(-1, keepdim=True)), dim=-1)
    offset = 1
    while offset < maxima.shape[-1]:
        prefix = torch.maximum(maxima[..., :-offset], maxima[..., offset:])
        maxima = torch.cat((prefix, maxima[..., -offset:]), dim=-1)
        offset *= 2

    scale = (maxima - maxima[..., :1]).exp_()
    blocks.sub_(maxima[..., :count, None]).exp_()
    denominator = (blocks.sum(-1) * scale[..., :count]).sum(-1, keepdim=True)
    if tail.shape[-1]:
        tail.sub_(maxima[..., -1:]).exp_()
        denominator.add_(tail.sum(-1, keepdim=True) * scale[..., -1:])

    # Round the exponentials before rescaling, keeping the denominator in FP32.
    weights = scores.bfloat16().float()
    weights[..., :end].unflatten(-1, (count, width)).mul_(scale[..., :count, None])
    if tail.shape[-1]:
        weights[..., end:].mul_(scale[..., -1:])
    return ((weights @ value.float()) / denominator).bfloat16()


def joint_attention(query, key, value, *args, **kwargs):
    if query.shape != (2, 24, 4685, 64):
        return SDPA(query, key, value, *args, **kwargs)
    # Process eight heads per launch to bound the FP32 score buffer.
    heads = (
        attention_heads(q, k, v)
        for q, k, v in zip(query.split(8, 1), key.split(8, 1), value.split(8, 1))
    )
    return torch.cat(list(heads), dim=1)


def group_norm(module, x):
    batch, channels = x.shape[:2]
    groups = module.num_groups
    values = x.float().reshape(batch, groups, -1)
    mean = values.mean(-1, keepdim=True)
    variance = (values - mean).square().mean(-1, keepdim=True)
    # Store both moments in BF16 before forming the FP32 affine transform.
    inv_std = torch.rsqrt(variance + module.eps).bfloat16().float()
    scale = inv_std * module.weight.float().reshape(1, groups, -1)
    bias = module.bias.float().reshape(1, groups, -1) - scale * mean.bfloat16().float()
    output = values.reshape(batch, channels, -1) * scale.reshape(batch, channels, 1)
    return (output + bias.reshape(batch, channels, 1)).reshape_as(x).bfloat16()


def install(pipe):
    forward = pipe.transformer.forward

    @wraps(forward)
    def run(*args, **kwargs):
        with patch.object(F, "scaled_dot_product_attention", joint_attention):
            return forward(*args, **kwargs)

    pipe.transformer.forward = run
    for module in pipe.vae.decoder.modules():
        if type(module) is torch.nn.GroupNorm:
            module.eps = float(torch.tensor(module.eps, dtype=torch.bfloat16))
            module.forward = MethodType(group_norm, module)
