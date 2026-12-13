"""Run FancyVideo's flattened attention heads with MetaX PyTorch."""

from torch.nn.functional import scaled_dot_product_attention


def sdpa(query, key, value, attn_bias=None):
    if attn_bias is not None:
        attn_bias = attn_bias.unsqueeze(1)
    return scaled_dot_product_attention(
        query.unsqueeze(1),
        key.unsqueeze(1),
        value.unsqueeze(1),
        attn_mask=attn_bias,
    ).squeeze(1)
