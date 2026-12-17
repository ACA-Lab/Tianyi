"""FP16 attention and LayerNorm for the SD 2.1 text encoder."""

import math
from functools import partial

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.ernie_image_q4_k_m.arithmetic import exp2, rsqrt
from tianyi.platforms.MLU_590.wan13b_causvid_musubi.ops import combine, fuse, project


def layer_norm(layer, hidden):
    x = hidden[0].cpu().float()
    mean = torch.zeros(len(x), 128)
    variance = torch.zeros_like(mean)
    values = x.reshape(len(x), 2, 128, 4).transpose(2, 3).flatten(1, 2)
    for count, value in enumerate(values.unbind(1), 1):
        delta = value - mean
        mean = fuse(delta, torch.tensor(1 / count, dtype=torch.float32), mean)
        variance = fuse(delta, value - mean, variance)
    stats = combine(
        [v.view(len(x), 4, 32) for v in (mean, variance, torch.full_like(mean, count))]
    )
    mean, variance, count = combine([v.flatten(1) for v in stats])
    normalized = (x - mean) * rsqrt(variance / count + layer.eps)
    result = fuse(normalized, layer.weight.cpu().float(), layer.bias.cpu().float())
    return result.half().unsqueeze(0).to(hidden.device)


def denominator(weights):
    lanes = weights.reshape(16, 77, 8, 4, 2).transpose(-2, -3).flatten(-2)
    return sum(lanes.unbind(-1))


def products(lhs, rhs):
    return torch.stack([project(x, y) for x, y in zip(lhs, rhs, strict=True)])


def attention(
    layer,
    hidden_states,
    attention_mask=None,
    causal_attention_mask=None,
    output_attentions=False,
):
    if attention_mask is not None or causal_attention_mask is None or output_attentions:
        raise ValueError("Expected causal CLIP attention without padding")
    if hidden_states.shape != (1, 77, 1024):
        raise ValueError("Expected 77 tokens from the SD 2.1 text encoder")
    query, key, value = [
        proj(hidden_states)[0].view(77, 16, 64).transpose(0, 1).cpu().float()
        for proj in (layer.q_proj, layer.k_proj, layer.v_proj)
    ]
    # Two 64-key blocks. Round each block's weights before multiplying by V.
    key = F.pad(key, (0, 0, 0, 51))
    value = F.pad(value, (0, 0, 0, 51))
    scores = products(query, key.transpose(1, 2))
    scores[:, :, 77:] = -torch.inf
    scores[:, :, :77].masked_fill_(
        causal_attention_mask.cpu().view(77, 77) < -1e4, -torch.inf
    )
    factor = torch.tensor(math.log2(math.e) / 8)
    peak = scores.amax(-1, keepdim=True)
    first_peak = scores[:, :, :64].amax(-1, keepdim=True)
    first = exp2(scores[:, :, :64] * factor - first_peak * factor)
    second = exp2(scores[:, :, 64:] * factor - peak * factor)
    scale = exp2((first_peak - peak) * factor)
    result = (products(first.half(), value[:, :64]) * scale).contiguous()
    for weights, values, out in zip(second.half(), value[:, 64:], result, strict=True):
        project(weights, values, out)
    a, b, c, d = (denominator(first) * scale + denominator(second)).unbind(-1)
    total = ((a + b) + (c + d))[..., None]
    context = (result * (1 / total)).transpose(0, 1).reshape(1, 77, 1024).half()
    return layer.out_proj(context.to(hidden_states.device)), None


def install(encoder):
    for layer in encoder.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(layer_norm, layer)
    for block in encoder.text_model.encoder.layers:
        block.self_attn.forward = partial(attention, block.self_attn)
