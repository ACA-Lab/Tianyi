import torch
from torch.nn.functional import scaled_dot_product_attention


def attend(query, key, value, mask):
    if mask is None:
        return scaled_dot_product_attention(query, key, value)

    # Limit attention scores to 512 query rows across all 18,002 keys.
    blocks = []
    for q, bias in zip(query.split(512, dim=-2), mask.split(512, dim=-2), strict=True):
        blocks.append(scaled_dot_product_attention(q, key, value, attn_mask=bias))
    return torch.cat(blocks, dim=-2)
