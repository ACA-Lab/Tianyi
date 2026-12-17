"""Reproduce the BF16 attention reductions used by CLIP, SigLIP and FLUX."""

import math
from types import MethodType, SimpleNamespace

import attention_processor
import torch
import torch.nn.functional as F


def tiled_attention(q, k, v, *, full_scores=False):
    # Process keys in reverse order. Each tile rescales the running softmax.
    scale = math.log2(math.e) * q.size(-1) ** -0.5
    q, k, v = q.float(), k.float(), v.float()
    scores = q @ k.transpose(-1, -2) if full_scores else None
    maximum = None
    total = denominator = 0
    for start in reversed(range(0, k.size(-2), 64)):
        block = slice(start, start + 64)
        if scores is None:
            logits = q @ k[..., block, :].transpose(-1, -2)
        else:
            logits = scores[..., block]
        peak = logits.amax(-1, keepdim=True)
        factor = 0
        if maximum is not None:
            peak = torch.maximum(peak, maximum)
            factor = torch.exp2((maximum - peak) * scale)
        p = torch.exp2(logits * scale - peak * scale)
        total = total * factor + p.bfloat16().float() @ v[..., block, :]
        denominator = denominator * factor + p.sum(-1, keepdim=True)
        maximum = peak
    return (total / denominator).bfloat16()


def flux_attention(q, k, v, **kwargs):
    # The 128 reference tokens use the native attention path.
    if k.size(-2) != 2048:
        return F.scaled_dot_product_attention(q, k, v, **kwargs)
    with torch.autocast(q.device.type, enabled=False):
        return tiled_attention(q, k, v)


def project_heads(layer, x, head_dim):
    return layer(x).view(x.size(0), x.size(1), -1, head_dim).transpose(1, 2)


def vision_attention(self, hidden_states, *args, **kwargs):
    x = hidden_states
    q, k, v = (
        project_heads(layer, x, 72) for layer in (self.q_proj, self.k_proj, self.v_proj)
    )
    with torch.autocast(x.device.type, enabled=False):
        y = tiled_attention(q, k, v, full_scores=True)
    return self.out_proj(y.transpose(1, 2).reshape_as(x)), None


def clip_attention(
    self, hidden_states, attention_mask=None, causal_attention_mask=None, **kwargs
):
    x = hidden_states
    q, k, v = (
        project_heads(layer, x, self.head_dim).float()
        for layer in (self.q_proj, self.k_proj, self.v_proj)
    )
    logits = q @ k.transpose(-1, -2)
    if attention_mask is not None:
        logits += attention_mask.float() / self.scale
    if causal_attention_mask is not None:
        logits += causal_attention_mask.float() / self.scale
    else:
        logits.masked_fill_(
            torch.ones_like(logits, dtype=torch.bool).triu(1), -torch.inf
        )
    scale = math.log2(math.e) * self.scale
    p = torch.exp2(logits * scale - logits.amax(-1, keepdim=True) * scale)
    y = (p.bfloat16().float() @ v) / p.sum(-1, keepdim=True)
    return self.out_proj(y.bfloat16().transpose(1, 2).reshape_as(x)), None


def install_attention(adapter):
    attention_processor.F = SimpleNamespace(scaled_dot_product_attention=flux_attention)
    for block in adapter.image_encoder.vision_model.encoder.layers:
        block.self_attn.forward = MethodType(vision_attention, block.self_attn)
    for block in adapter.pipe.text_encoder.text_model.encoder.layers:
        block.self_attn.forward = MethodType(clip_attention, block.self_attn)
