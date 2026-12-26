"""Map JoyHallo's flattened-head xFormers calls to PyTorch SDPA."""

from torch.nn.functional import scaled_dot_product_attention


def memory_efficient_attention(query, key, value, attn_bias=None, op=None, scale=None):
    mask = attn_bias.unsqueeze(1) if attn_bias is not None else None
    return scaled_dot_product_attention(
        query.unsqueeze(1),
        key.unsqueeze(1),
        value.unsqueeze(1),
        attn_mask=mask,
        scale=scale,
    ).squeeze(1)
