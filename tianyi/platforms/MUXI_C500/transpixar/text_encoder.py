"""BF16 T5 projections and reductions for CogVideoX's 226-token encoder."""

import math
from functools import lru_cache, partial

import torch
from torch.nn.functional import pad
from transformers.activations import NewGELUActivation
from transformers.models.t5.modeling_t5 import T5Attention, T5LayerNorm

from tianyi.platforms.MUXI_C500.photomaker_v2.operators import project, tables


@lru_cache
def offsets(name):
    return tables()[name].cuda()


def rms_norm(layer, hidden_states):
    x = hidden_states.float().reshape(-1, 4096)
    squares = x.square().reshape(-1, 32, 32, 4)
    total = sum(sum(squares.unbind(1)).unbind(-1))
    while total.size(1) > 1:
        total = total[:, ::2] + total[:, 1::2]
    variance = total / 4096 + layer.variance_epsilon
    inv = (1 / variance.double().sqrt()).float()
    index = (variance.view(torch.int32) - (127 << 23)) & 0xFFFFFF
    inv.view(torch.int32).add_(offsets("rsqrt")[index].int())
    return ((x * inv).bfloat16() * layer.weight).reshape_as(hidden_states)


def softmax(scores):
    x = scores.float()
    x = x - x.amax(-1, keepdim=True)
    values = x.double().exp().float()
    # The shared table starts at 2^-26. T5 uses offsets from 2^-25.
    delta = offsets("exp")[1 << 23 :]
    index = (-x).contiguous().view(torch.int32) - (102 << 23)
    correction = delta[index.clamp(0, len(delta) - 1).long()]
    values.view(torch.int32).add_(
        torch.where((index >= 0) & (index < len(delta)), correction, 0).int()
    )
    total = sum(pad(values, (0, 30)).reshape(-1, 8, 32).unbind(1))
    while total.size(1) > 1:
        total = sum(total.chunk(2, 1))
    return (values / total.reshape(*values.shape[:-1], 1)).bfloat16()


def linear(layer, x):
    if x.size(-1) != 10240:
        return project(x, layer.weight).bfloat16()
    # The feed-forward output rounds to BF16 after each partial projection.
    result = 0
    for features, weight in zip(x.split(3456, -1), layer.weight.split(3456, 1)):
        result = (project(features, weight) + result).bfloat16().float()
    return result.bfloat16()


def attention(
    layer, hidden_states, mask=None, position_bias=None, cache_position=None, **kwargs
):
    def heads(projection):
        return projection(hidden_states).view(226, layer.n_heads, 64).transpose(0, 1)

    q, k, v = heads(layer.q), heads(layer.k), heads(layer.v)
    scores = torch.stack([project(a, b) for a, b in zip(q, k)]).bfloat16().unsqueeze(0)
    if position_bias is None:
        position_bias = layer.compute_bias(
            226, 226, device=scores.device, cache_position=cache_position
        )
        if mask is not None:
            position_bias = position_bias + mask[..., :226]
    weights = softmax(scores.add_(position_bias))[0]
    # Finish the first 34 keys in a group of eight before the remaining 192.
    weights = torch.cat((pad(weights[:, :, :34], (0, 6)), weights[:, :, 34:]), 2)
    v = torch.cat((pad(v[:, :34], (0, 0, 0, 6)), v[:, 34:]), 1)
    context = torch.stack([project(a, b.T) for a, b in zip(weights, v)]).bfloat16()
    output = context.transpose(0, 1).reshape(1, 226, layer.inner_dim)
    return layer.o(output), None, position_bias


def gelu(x):
    return (
        0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x.pow(3.0))))
    )


def install(model):
    for layer in model.encoder.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.forward = partial(linear, layer)
        elif isinstance(layer, T5LayerNorm):
            layer.forward = partial(rms_norm, layer)
        elif isinstance(layer, T5Attention):
            layer.forward = partial(attention, layer)
        elif isinstance(layer, NewGELUActivation):
            layer.forward = gelu
