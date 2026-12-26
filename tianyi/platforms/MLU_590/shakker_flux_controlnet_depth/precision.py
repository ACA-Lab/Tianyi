"""BF16 projection and attention order for Shakker FLUX Depth on MLU590."""

from functools import partial

import torch
from torch.nn import functional as F


def attention(query, key, value, *, attn_mask, backend, parallel_config):
    if attn_mask is not None or backend is not None or parallel_config is not None:
        raise ValueError("Shakker FLUX Depth expects unmasked single-device attention")

    query, key, value = (x.transpose(1, 2) for x in (query, key, value))
    # Split the scale across Q and K before the BF16 dot product.
    scale = query.size(-1) ** -0.25
    keys = (key * scale).transpose(-2, -1)
    blocks = []
    for part in query.split(512, dim=2):
        scores = (part * scale) @ keys
        blocks.append(scores.softmax(-1) @ value)
    return torch.cat(blocks, dim=2).transpose(1, 2)


def t5_projection(layer, x):
    # Each partial projection and each addition rounds to BF16.
    width = 1408 if layer.in_features == 4096 else 3456
    chunks = zip(x.split(width, -1), layer.weight.split(width, 1), strict=True)
    parts = (F.linear(a.contiguous(), b.contiguous()) for a, b in chunks)
    total = next(parts)
    for part in parts:
        total = part + total
    return total


def conv_with_bias(module, values, weight, bias):
    result = F.conv2d(
        values,
        weight,
        None,
        module.stride,
        module.padding,
        module.dilation,
        module.groups,
    )
    return result + bias.reshape(1, -1, 1, 1)


def install(pipe):
    for block in pipe.text_encoder_2.encoder.block:
        attn = block.layer[0].SelfAttention
        output = block.layer[1].DenseReluDense.wo
        for layer in (attn.q, attn.k, attn.v, attn.o, output):
            layer.forward = partial(t5_projection, layer)

    for layer in pipe.vae.modules():
        if not isinstance(layer, torch.nn.Conv2d) or layer.bias is None:
            continue
        if layer.kernel_size == (3, 3) and layer.stride == (1, 1):
            layer._conv_forward = partial(conv_with_bias, layer)
