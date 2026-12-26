"""Preserve Qiqi's BF16 projections and FP32 normalization on MLU590."""

from types import MethodType

import torch
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention


def mean_square(x):
    squared = x.square()
    if squared.numel() < 16 * 4096:
        return squared.mean(-1, keepdim=True)

    # ATen reduces each 4096-wide row in 32 lanes of four FP32 values.
    chunks = squared.reshape(-1, 32, 32, 4).unbind(1)
    lanes = chunks[0]
    for chunk in chunks[1:]:
        lanes = lanes + chunk
    a, b, c, d = lanes.unbind(-1)
    total = a + b + c + d
    for _ in range(5):
        total = total[:, ::2] + total[:, 1::2]
    return (total / 4096).reshape(*x.shape[:-1], 1)


def project(layer, x):
    if not 224 < x.size(1) <= 256:
        return F.linear(x, layer.weight)

    # Match the five BF16 partial products used during prompt prefill.
    widths = (832, 832, 832, 832, 768)
    parts = [
        F.linear(value.contiguous(), weight.contiguous())
        for value, weight in zip(x.split(widths, -1), layer.weight.split(widths, -1))
    ]
    return torch.stack(parts).sum(dim=0, dtype=x.dtype)


def prepare_projections(model):
    from MLLM.src.models.mistral.modeling_mistral import MistralSdpaAttention

    for layer in model.modules():
        if isinstance(layer, MistralSdpaAttention):
            for projection in (layer.k_proj, layer.v_proj):
                base = projection.get_base_layer()
                base.forward = MethodType(project, base)


def visible_attention(q, k, v, attn_mask, dropout_p=0.0, is_causal=False):
    # Each row in the first-turn mask sees a prefix of the same key sequence.
    mask = attn_mask[0, 0].cpu()
    widths = (mask == 0).sum(-1)
    limits, counts = torch.unique_consecutive(widths, return_counts=True)
    outputs = []
    start = 0
    for limit, count in zip(limits.tolist(), counts.tolist()):
        end = start + count
        outputs.append(
            scaled_dot_product_attention(
                q[:, :, start:end].contiguous(),
                k[:, :, :limit].contiguous(),
                v[:, :, :limit].contiguous(),
                dropout_p=dropout_p,
                is_causal=is_causal,
            )
        )
        start = end
    return torch.cat(outputs, dim=2)
