"""Preserve FP16 reductions for the 1024- and 1280-wide CLIP text encoders."""

from functools import partial

import torch

from tianyi.platforms.MLU_590.kohaku_xl_epsilon import tables
from tianyi.platforms.MLU_590.kohaku_xl_epsilon.precision import gelu, layer_norm
from tianyi.platforms.MLU_590.trinart_cuda_successor.clip import causal_attention
from tianyi.platforms.MLU_590.wan13b_causvid_musubi.ops import project


def linear(layer, x):
    values = x[0]
    if layer.in_features in (4096, 5120):
        width = 1408 if layer.in_features == 4096 else 1728
        chunks = zip(values.split(width, 1), layer.weight.split(width, 1), strict=True)
        result = sum(project(a, b.T).half().float() for a, b in chunks)
        return (result.half() + layer.bias)[None]
    if layer.out_features in (4096, 5120):
        return (project(values, layer.weight.T) + layer.bias).half()[None]

    # The two partial products use alternating groups of 32 input channels.
    indices = (
        torch.arange(layer.in_features).view(-1, 2, 32).transpose(0, 1).reshape(2, -1)
    )
    left, right = (project(values[:, i], layer.weight[:, i].T) for i in indices)
    return (left + layer.bias + right).half()[None]


def attention(layer, hidden_states, **kwargs):
    q, k, v = [
        projection(hidden_states).view(77, -1, 64).transpose(0, 1)
        for projection in (layer.q_proj, layer.k_proj, layer.v_proj)
    ]
    return layer.out_proj(causal_attention(q, k, v)), None


def prepare(encoder):
    roots = tables.load(tables.RSQRT, torch.int32, "cpu")
    activations = tables.load(tables.GELU, torch.float16, "cpu")
    for layer in encoder.text_model.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(layer_norm, roots, layer)
        elif isinstance(layer, torch.nn.Linear):
            layer.forward = partial(linear, layer)
    for block in encoder.text_model.encoder.layers:
        block.self_attn.forward = partial(attention, block.self_attn)
        block.mlp.activation_fn.forward = partial(gelu, activations)
