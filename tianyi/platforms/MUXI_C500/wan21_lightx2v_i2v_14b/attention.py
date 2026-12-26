"""Use MetaX FlashAttention for LightX2V's long, unmasked BF16 attention."""

from types import SimpleNamespace

import torch
from flash_attn import flash_attn_func
from lightx2v.common.ops.attn import torch_sdpa
from torch.nn.functional import scaled_dot_product_attention

MATH_ATTENTION_BYTES = 8 * 1024**3


def attention(
    q,
    k,
    v,
    *,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    if (
        q.ndim == k.ndim == v.ndim == 4
        and q.device.type == k.device.type == v.device.type == "cuda"
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.shape[:2] == k.shape[:2]
        and k.shape == v.shape
        and q.shape[-1] == k.shape[-1] == 128
        and attn_mask is None
        and dropout_p == 0
        and not is_causal
        and not enable_gqa
        and q.shape[0] * q.shape[1] * q.shape[2] * k.shape[2] * 4 > MATH_ATTENTION_BYTES
    ):
        return flash_attn_func(
            *(x.transpose(1, 2).contiguous() for x in (q, k, v)),
            dropout_p=0.0,
            softmax_scale=scale,
            causal=False,
        ).transpose(1, 2)
    return scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )


def install():
    torch_sdpa.F = SimpleNamespace(scaled_dot_product_attention=attention)
