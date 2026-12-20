"""BF16 rounding and attention order for SANA-1600M."""

import math
from functools import partial

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.ernie_image_q4_k_m.arithmetic import exp

from . import kernels


def exponent(x):
    return x.contiguous().view(torch.int32) & 0x7F800000


def patch_product(x, weight):
    # Each patch has 32 channels. Truncate after every group of eight products.
    x, weight = x.float(), weight.float()
    acc = x.new_zeros((len(x), len(weight)))
    for a, b in zip(x.split(8, dim=1), weight.split(8, dim=1), strict=True):
        power = (exponent(a)[:, None, :] - (127 << 23) + exponent(b)[None, :, :]).amax(
            -1
        )
        power = torch.maximum(exponent(acc), power).clamp_min(47 << 23)
        scale = ((139 << 23) - power + (139 << 23)).contiguous().view(torch.float32)
        products = a[:, None, :] * b[None, :, :]
        total = (acc * scale).int() + (products * scale.unsqueeze(-1)).int().sum(
            -1, dtype=torch.int32
        )
        rounded = total.float()
        away = (rounded.int().abs() > total.abs()).int()
        rounded = (rounded.view(torch.int32) - away).view(torch.float32)
        acc = rounded * (power - (24 << 23)).contiguous().view(torch.float32)
    return acc.bfloat16()


def patch_embedding(layer, x):
    rows = x.permute(0, 2, 3, 1).reshape(-1, 32)
    out = torch.cat(
        [patch_product(tile, layer.weight[:, :, 0, 0]) for tile in rows.split(256)]
    )
    return (out + layer.bias).reshape(2, 32, 32, 2240).permute(0, 3, 1, 2).contiguous()


def time_features(frequencies, steps):
    angles = (steps.cpu()[:, None] * frequencies).double()
    return torch.cat((angles.cos(), angles.sin()), dim=-1).float().to(steps.device)


def time_projection(layer, x):
    parts = zip(x.split(64, dim=1), layer.weight.split(64, dim=1), strict=True)
    values = [F.linear(a.contiguous(), b.contiguous()) for a, b in parts]
    return torch.stack(values).float().sum(0).bfloat16() + layer.bias


def caption_norm(layer, x):
    values = x.float()
    inv = torch.rsqrt(values.square().mean(-1, keepdim=True) + layer.eps)
    return (layer.weight * (values * inv)).to(x.dtype)


def projection(layer, x):
    rows = x.reshape(-1, 2240)
    result = x.new_empty((len(rows), len(layer.weight)))
    kernels.multiply(rows.T.contiguous(), layer.weight.T.contiguous(), result)
    result = result.view(*x.shape[:-1], -1)
    return result if layer.bias is None else result + layer.bias


def linear_attention(
    attn,
    hidden_states,
    encoder_hidden_states=None,
    attention_mask=None,
    *,
    ordered=False,
):
    def heads(layer):
        values = layer(hidden_states)
        return values.transpose(1, 2).unflatten(1, (attn.heads, -1))

    query = heads(attn.to_q).relu().float()
    key = heads(attn.to_k).transpose(2, 3).relu().float()
    value = heads(attn.to_v).float()
    # The last row accumulates the normalizer alongside the values.
    value = F.pad(value, (0, 0, 0, 1), value=1.0)
    if ordered:
        vk = kernels.ordered(
            value.transpose(2, 3).reshape(-1, 1024, 33), key.reshape(-1, 1024, 32)
        )
        out = kernels.ordered(vk, query.reshape(-1, 32, 1024))
        out = out.view(len(query), attn.heads, 1024, 33).transpose(2, 3)
    else:
        out = (value @ key) @ query
    out = out[:, :, :-1] / (out[:, :, -1:] + 1e-8)
    out = out.flatten(1, 2).transpose(1, 2).bfloat16()
    return attn.to_out[1](attn.to_out[0](out))


def cross_attention(attn, hidden_states, encoder_hidden_states, attention_mask):
    batch, tokens, channels = hidden_states.shape
    length = encoder_hidden_states.size(1)
    bias = attn.prepare_attention_mask(attention_mask, length, batch).view(
        batch, attn.heads, -1, length
    )

    def heads(x):
        return x.view(batch, -1, attn.heads, channels // attn.heads).transpose(1, 2)

    q = heads(attn.to_q(hidden_states))
    k = heads(attn.to_k(encoder_hidden_states))
    v = heads(attn.to_v(encoder_hidden_states))
    scores = (q.float() @ k.transpose(-2, -1).float()) * (112**-0.5) + bias.float()
    weights = torch.exp(scores - scores.amax(-1, keepdim=True))
    numerator = weights.bfloat16().float() @ v.float()
    out = (numerator / weights.sum(-1, keepdim=True)).bfloat16()
    out = out.transpose(1, 2).reshape(batch, tokens, channels)
    return attn.to_out[1](attn.to_out[0](out)) / attn.rescale_output_factor


def convolution(layer, x):
    return layer._conv_forward(x, layer.weight, None) + layer.bias[None, :, None, None]


def install(model):
    patch = model.patch_embed.proj
    patch.forward = partial(patch_embedding, patch)
    time = model.time_embed.emb
    frequencies = exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)
    time.time_proj.forward = partial(time_features, frequencies)
    first = time.timestep_embedder.linear_1
    first.forward = partial(time_projection, first)
    model.caption_norm.forward = partial(caption_norm, model.caption_norm)
    for index, block in enumerate(model.transformer_blocks):
        block.attn1.set_processor(partial(linear_attention, ordered=index == 0))
        block.attn2.set_processor(cross_attention)
        for layer in (block.ff.conv_inverted, block.ff.conv_depth):
            layer.forward = partial(convolution, layer)
    first_block = model.transformer_blocks[0]
    first_block.norm1.forward = kernels.norm
    attention = first_block.attn1
    for layer in (attention.to_q, attention.to_k, attention.to_v, attention.to_out[0]):
        layer.forward = partial(projection, layer)
