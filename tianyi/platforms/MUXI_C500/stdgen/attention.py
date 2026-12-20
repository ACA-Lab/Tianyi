"""Run the canonical and multiview attention layers with PyTorch SDPA."""

from torch.nn.functional import scaled_dot_product_attention


def sdpa(query, key, value, attn_bias=None):
    if query.ndim == 3:
        q, k, v = (x.unsqueeze(1) for x in (query, key, value))
        if attn_bias is not None and attn_bias.ndim == 3:
            attn_bias = attn_bias[:, None]
        return scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)[:, 0]
    q, k, v = (x.transpose(1, 2) for x in (query, key, value))
    return scaled_dot_product_attention(q, k, v, attn_mask=attn_bias).transpose(1, 2)
