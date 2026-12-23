"""Translate CharacterGen's packed heads and DINOv2's explicit heads to SDPA."""

from torch.nn.functional import scaled_dot_product_attention


def memory_efficient_attention(
    query, key, value, attn_bias=None, p=0.0, scale=None, op=None
):
    if op is not None:
        raise ValueError("CharacterGen uses the default attention operator")
    packed = query.ndim == 3
    if packed:
        q, k, v = (t.unsqueeze(1) for t in (query, key, value))
        if attn_bias is not None and attn_bias.ndim == 3:
            attn_bias = attn_bias.unsqueeze(1)
    else:
        q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    result = scaled_dot_product_attention(
        q, k, v, attn_mask=attn_bias, dropout_p=p, scale=scale
    )
    return result.squeeze(1) if packed else result.transpose(1, 2)
