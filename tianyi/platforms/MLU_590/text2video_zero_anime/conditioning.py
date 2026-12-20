"""Preserve the FP16 reductions in PAIR's CLIP and timestep embeddings."""

import math
from functools import partial

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.dreammat.clip import products
from tianyi.platforms.MLU_590.ernie_image_q4_k_m.arithmetic import exp, exp2
from tianyi.platforms.MLU_590.timestep_embedding import use_timestep_embedding
from tianyi.platforms.MLU_590.trinart_cuda_successor.clip import (
    denominator,
    layer_norm,
    linear,
)
from tianyi.platforms.MLU_590.wan13b_causvid_musubi.ops import project

from .tables import activate


def quick_gelu(hidden):
    x = hidden.cpu()
    exponent = -(x.float() * 1.702).half().float()
    values = exp(exponent.clamp(max=88)).masked_fill(exponent > 88, torch.inf)
    return (x * (1 / (1 + values)).half()).to(hidden.device)


def attention(
    layer,
    hidden_states,
    attention_mask=None,
    causal_attention_mask=None,
    output_attentions=False,
):
    if attention_mask is not None or causal_attention_mask is None or output_attentions:
        raise ValueError("Expected causal CLIP attention without padding")
    q, k, v = [
        proj(hidden_states)[0].view(77, 12, 64).transpose(0, 1).cpu()
        for proj in (layer.q_proj, layer.k_proj, layer.v_proj)
    ]
    k, v = (F.pad(x, (0, 0, 0, 51)) for x in (k, v))
    logits = products(q, k.transpose(1, 2))
    logits.masked_fill_(torch.ones(77, 128, dtype=torch.bool).triu(1), -torch.inf)
    first, last = logits.chunk(2, dim=-1)
    factor = math.log2(math.e) / 8
    old = first.amax(-1, keepdim=True)
    peak = logits.amax(-1, keepdim=True)
    left = exp2(first * factor - old * factor)
    right = exp2(last * factor - peak * factor)
    # Rescale the first 64 keys before adding the final 13.
    scale = exp2((old - peak) * factor)
    result = (products(left.half(), v[:, :64]) * scale).contiguous()
    for weights, values, out in zip(right.half(), v[:, 64:], result, strict=True):
        project(weights, values, out)
    total = denominator(left) * scale + denominator(right)
    context = (result * (1 / total)).transpose(0, 1).reshape(1, 77, 768)
    return layer.out_proj(context.to(hidden_states)), None


def split_projection(x, weight):
    # Alternate 32-channel tiles between the two accumulators.
    indices = torch.arange(x.size(1)).view(-1, 2, 32).transpose(0, 1).reshape(2, -1)
    return tuple(project(x[:, i], weight[:, i].T) for i in indices)


def time_projection(layer, hidden):
    x = hidden.cpu()
    weight, bias = layer.weight.cpu(), layer.bias.cpu()
    if len(x) == 8 and (layer.in_features == 320 or layer.out_features == 1280):
        out = (project(x, weight.T) + bias).half()
    elif layer.in_features == 320:
        chunks = zip(x.split(128, 1), weight.split(128, 1), strict=True)
        out = (
            sum(sum(split_projection(a, w)).half().float() for a, w in chunks).half()
            + bias
        )
    else:
        left, right = split_projection(x, weight)
        out = (left + bias + right).half()
    return out.to(hidden.device)


def install(pipe):
    for layer in pipe.text_encoder.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(layer_norm, layer)
        elif isinstance(layer, torch.nn.Linear):
            layer.forward = partial(linear, layer)
    for block in pipe.text_encoder.text_model.encoder.layers:
        block.self_attn.forward = partial(attention, block.self_attn)
        block.mlp.activation_fn.forward = quick_gelu

    use_timestep_embedding(pipe.unet.time_proj)
    embedding = pipe.unet.time_embedding
    embedding.act.forward = partial(activate, "silu")
    for layer in (embedding.linear_1, embedding.linear_2):
        layer.forward = partial(time_projection, layer)
