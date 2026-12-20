"""Match the FP16 reductions of TrinArt's 12-head CLIP encoder."""

from functools import partial

import numpy as np
import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.dreammat.clip import products
from tianyi.platforms.MLU_590.ernie_image_q4_k_m.arithmetic import exp2, rsqrt
from tianyi.platforms.MLU_590.wan13b_causvid_musubi.ops import combine, fuse, project


def layer_norm(layer, hidden):
    x = hidden[0].cpu().float()
    # The last 64 lanes receive four values each, the first 64 receive eight.
    mean = torch.zeros(len(x), 128)
    variance = torch.zeros_like(mean)
    count = torch.zeros_like(mean)
    for block in x.reshape(len(x), 192, 4).split(128, dim=1):
        lanes = slice(None, block.size(1))
        for value in block.unbind(-1):
            count[:, lanes] += 1
            delta = value - mean[:, lanes]
            mean[:, lanes] = fuse(delta, 1 / count[:, lanes], mean[:, lanes])
            variance[:, lanes] = fuse(delta, value - mean[:, lanes], variance[:, lanes])
    stats = combine([t.view(len(x), 4, 32) for t in (mean, variance, count)])
    mean, variance, count = combine([t.flatten(1) for t in stats])
    normalized = (x - mean) * rsqrt(variance / count + layer.eps)
    result = fuse(normalized, layer.weight.cpu().float(), layer.bias.cpu().float())
    return result.half()[None].to(hidden.device)


def linear(layer, x):
    weight, bias = layer.weight.cpu(), layer.bias.cpu()
    values = x.reshape(77, -1).cpu()
    if layer.out_features == 3072:
        result = (project(values, weight.T) + bias).half()
    else:
        width = 256 if layer.in_features == 768 else 448
        parts = zip(values.split(width, 1), weight.split(width, 1), strict=True)
        total = sum(project(a, b.T).half().float() for a, b in parts)
        result = total.half() + bias
    return result[None].to(x.device)


def quick_gelu(x):
    values = x.cpu()
    return (values * torch.sigmoid(1.702 * values)).to(x.device)


def exponent(x):
    result = exp2(x)
    tail = x < -125
    result[tail] = torch.from_numpy(np.exp2(x[tail].double().numpy()).astype("float32"))
    return result


def denominator(weights):
    lanes = weights.reshape(weights.size(0), 77, -1, 4, 2)
    total = 0
    for group in lanes.split(4, dim=2):
        a, b, c, d = sum(group.transpose(2, 3).flatten(3).unbind(3)).unbind(2)
        total = total + ((a + b) + (c + d))
    return total.unsqueeze(-1)


def attention(
    layer,
    hidden_states,
    attention_mask=None,
    causal_attention_mask=None,
    output_attentions=False,
):
    if attention_mask is not None or causal_attention_mask is None or output_attentions:
        raise ValueError("Expected causal CLIP attention without padding")
    query, key, value = [
        proj(hidden_states)[0].view(77, 12, 64).transpose(0, 1).cpu()
        for proj in (layer.q_proj, layer.k_proj, layer.v_proj)
    ]
    context = causal_attention(query, key, value)
    return layer.out_proj(context.to(hidden_states.device)), None


def causal_attention(query, key, value):
    scores = products(query, F.pad(key, (0, 0, 0, 3)).transpose(1, 2))[:, :, :77]
    scores.masked_fill_(torch.ones(77, 77, dtype=torch.bool).triu(1), -torch.inf)
    # The final 13 keys can change the maximum. Rescale the first block before adding them.
    left, right = scores.split(64, dim=-1)
    factor = 1.4426950408889634 / 8
    first_peak = left.amax(-1, keepdim=True) * factor
    peak = scores.amax(-1, keepdim=True) * factor
    first = exponent(left * factor - first_peak)
    second = F.pad(exponent(right * factor - peak), (0, 3))
    scale = exponent(first_peak - peak)
    result = (products(first.half(), value[:, :64]) * scale).contiguous()
    for weights, values, out in zip(second.half(), value[:, 64:], result, strict=True):
        project(weights, F.pad(values, (0, 0, 0, 3)), out)
    total = denominator(first) * scale + denominator(second)
    return (result * total.reciprocal()).half().transpose(0, 1).reshape(1, 77, -1)


def install(encoder):
    for layer in encoder.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(layer_norm, layer)
        elif isinstance(layer, torch.nn.Linear):
            layer.forward = partial(linear, layer)
    for block in encoder.text_model.encoder.layers:
        block.self_attn.forward = partial(attention, block.self_attn)
        block.mlp.activation_fn.forward = quick_gelu
