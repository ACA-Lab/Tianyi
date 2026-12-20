"""FP16 normalization and split projections in the video U-Net."""

from functools import partial

import torch

from tianyi.platforms.MLU_590.ernie_image_q4_k_m.arithmetic import rsqrt
from tianyi.platforms.MLU_590.wan13b_causvid_musubi.ops import combine, fuse, project

from .conditioning import split_projection
from .tables import activate


def merge(stats):
    while stats[0].size(-1) > 1:
        (mean, other), (var, other_var), (count, n) = [v.chunk(2, -1) for v in stats]
        total = count + n
        denom = total.clamp_min(1)
        ratio = n / denom
        stats = (
            fuse(ratio, other, (count / denom) * mean),
            fuse((other - mean).square(), count * ratio, var + other_var),
            total,
        )
    return stats


def normalize(layer, hidden):
    width = hidden.size(-1)
    x = hidden.cpu().float().reshape(-1, width)
    mean, variance, count = torch.zeros(3, len(x), 128).unbind()
    for block in x.reshape(len(x), -1, 4).split(128, 1):
        lanes = slice(None, block.size(1))
        for value in block.unbind(-1):
            count[:, lanes] += 1
            delta = value - mean[:, lanes]
            mean[:, lanes] = fuse(delta, 1 / count[:, lanes], mean[:, lanes])
            variance[:, lanes] = fuse(delta, value - mean[:, lanes], variance[:, lanes])

    # The 1280-channel kernel multiplies by the count before the warp reduction.
    reduce_warp = combine if width == 1280 else merge
    stats = reduce_warp([t.view(len(x), 4, 32) for t in (mean, variance, count)])
    mean, variance, count = merge([t.flatten(1) for t in stats])
    norm = (x - mean) * rsqrt(variance / count + layer.eps)
    out = fuse(norm, layer.weight.cpu().float(), layer.bias.cpu().float())
    return out.half().view_as(hidden).to(hidden.device)


def pieces(x, weight, width):
    for a, w in zip(x.split(width, 1), weight.split(width, 1), strict=True):
        yield project(a, w.T)


def projection(x, weight, bias, batch, middle):
    outputs, inputs = weight.shape
    if outputs == 320 and inputs == 768:
        if batch == 8:
            return sum(split_projection(x, weight))
        return sum(part.half().float() for part in pieces(x, weight, 128))

    if outputs == 640 and len(x) != 2048:
        if inputs == 640 and bias is None:
            return sum(split_projection(x, weight))
        if inputs == 2560:
            left, right = pieces(x, weight, 1280)
            return left.half().float() + (right + bias)

    if outputs == 1280:
        if inputs == 5120:
            if middle or batch == 2:
                return (
                    sum(part.half().float() for part in pieces(x, weight, 1728)).half()
                    + bias
                )
        elif middle and inputs == 1280 and batch == 2:
            if bias is None:
                return sum(pieces(x, weight, 192))
        elif batch == 2 or (middle and inputs == 1280):
            left, right = split_projection(x, weight)
            return left + right if bias is None else left + bias + right

    if outputs == 10240 and batch == 8 and not middle:
        left, right = pieces(x, weight, 640)
        return left.half().float() + (right + bias)

    result = project(x, weight.T)
    return result if bias is None else result + bias


def linear(layer, hidden, *, middle):
    x = hidden.cpu().reshape(-1, layer.in_features)
    bias = None if layer.bias is None else layer.bias.cpu()
    out = projection(x, layer.weight.cpu(), bias, len(hidden), middle)
    return out.half().view(*hidden.shape[:-1], layer.out_features).to(hidden.device)


def gated(layer, hidden_states):
    x, gate = layer.proj(hidden_states).cpu().chunk(2, dim=-1)
    return (x * activate("gelu", gate)).to(hidden_states.device)


def install(unet):
    for stage in (*unet.down_blocks, unet.mid_block, *unet.up_blocks):
        for attention in getattr(stage, "attentions", ()):
            (block,) = attention.transformer_blocks
            for norm in (block.norm1, block.norm2, block.norm3):
                norm.forward = partial(normalize, norm)
            activation = block.ff.net[0]
            activation.forward = partial(gated, activation)
            layers = [activation.proj, block.ff.net[2]]
            for attn in (block.attn1, block.attn2):
                layers.extend((attn.to_q, attn.to_k, attn.to_v, attn.to_out[0]))
            for layer in layers:
                layer.forward = partial(linear, layer, middle=stage is unet.mid_block)
