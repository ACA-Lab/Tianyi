"""Pony V7 projection and decoder reductions on C500."""

from functools import partial

import torch
import torch.nn.functional as F


def project(layer, x, *, cast_first=False):
    # Round each partial sum to FP16 at the same boundaries as the A100 GEMM.
    with torch.autocast(device_type=x.device.type, enabled=False):
        weight = layer.weight
        if cast_first:
            x, weight = x.float(), weight.float()
        width = 1664 if layer.in_features == 8192 else layer.in_features // 2
        total = None
        for start in range(0, layer.in_features, width):
            block = slice(start, start + width)
            part = F.linear(x[..., block].float(), weight[:, block].float())
            total = (part if total is None else part + total.float()).half()
        return total


def adapt_projections(model):
    encoder = model.cond_seq_linear
    encoder.forward = partial(project, encoder, cast_first=True)
    for block in model.single_layers:
        layer = block.modCX[1]
        layer.forward = partial(project, layer, cast_first=True)
    for block in model.double_layers:
        for layer in (
            block.modC[1],
            block.modX[1],
            block.attn.w1q,
            block.attn.w1k,
            block.attn.w1v,
            block.attn.w1o,
            block.mlpC.c_fc1,
            block.mlpC.c_fc2,
            block.mlpC.c_proj,
            block.mlpX.c_fc1,
            block.mlpX.c_fc2,
        ):
            layer.forward = partial(project, layer)


def decode_conv(layer, x):
    # Include the bias before rounding back to the VAE activation dtype.
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.conv2d(
            x.float(),
            layer.weight.float(),
            layer.bias.float() if layer.bias is not None else None,
            layer.stride,
            layer.padding,
            layer.dilation,
            layer.groups,
        ).to(x.dtype)


def adapt_decoder(decoder):
    for layer in decoder.modules():
        if isinstance(layer, torch.nn.Conv2d):
            layer.forward = partial(decode_conv, layer)
