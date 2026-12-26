"""Run MuseV attention with PyTorch SDPA on C500."""

from torch.nn import functional as F


def available():
    return hasattr(F, "scaled_dot_product_attention")


def memory_efficient_attention(query, key, value, attn_bias=None, scale=None, op=None):
    return F.scaled_dot_product_attention(
        query.unsqueeze(1),
        key.unsqueeze(1),
        value.unsqueeze(1),
        attn_mask=attn_bias.unsqueeze(1) if attn_bias is not None else None,
        scale=scale,
    ).squeeze(1)
