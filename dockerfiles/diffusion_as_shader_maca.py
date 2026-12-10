"""Bound attention memory and keep VAE inputs in the loaded C500 dtype."""

from contextlib import contextmanager

import torch.nn.functional as F
from diffusers import AutoencoderKLCogVideoX
from torch import cat


class C500AutoencoderKLCogVideoX(AutoencoderKLCogVideoX):
    def encode(self, x, *args, **kwargs):
        return super().encode(x.to(self.dtype), *args, **kwargs)

    def decode(self, z, *args, **kwargs):
        return super().decode(z.to(self.dtype), *args, **kwargs)


@contextmanager
def chunk_attention_queries():
    original = F.scaled_dot_product_attention

    def attention(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        rows = 512
        options = {
            "dropout_p": dropout_p,
            "is_causal": is_causal,
            "scale": scale,
            "enable_gqa": enable_gqa,
        }
        if query.size(-2) <= rows or is_causal or dropout_p or enable_gqa:
            return original(query, key, value, attn_mask=attn_mask, **options)
        row_mask = (
            attn_mask is not None
            and attn_mask.ndim >= 2
            and attn_mask.size(-2) == query.size(-2)
        )
        outputs = []
        for start in range(0, query.size(-2), rows):
            end = start + rows
            mask = attn_mask[..., start:end, :] if row_mask else attn_mask
            outputs.append(
                original(
                    query[..., start:end, :], key, value, attn_mask=mask, **options
                )
            )
        return cat(outputs, dim=-2)

    F.scaled_dot_product_attention = attention
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original
