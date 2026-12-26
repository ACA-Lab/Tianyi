"""Run FancyVideo's xFormers attention through MetaX PyTorch."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def memory_efficient_attention(
    query, key, value, attn_bias=None, p=0.0, scale=None, op=None, output_dtype=None
):
    single_head = query.ndim == 3
    if single_head:
        query, key, value = (tensor.unsqueeze(1) for tensor in (query, key, value))
        if attn_bias is not None and attn_bias.ndim == 3:
            attn_bias = attn_bias.unsqueeze(1)
    else:
        query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))

    output = []
    for start in range(0, query.shape[-2], 256):
        chunk = query[..., start : start + 256, :]
        mask = attn_bias
        if mask is not None and mask.shape[-2] != 1:
            mask = mask[..., start : start + chunk.shape[-2], :]
        output.append(
            scaled_dot_product_attention(
                chunk, key, value, attn_mask=mask, dropout_p=p, scale=scale
            )
        )
    result = torch.cat(output, dim=-2)
    result = result.squeeze(1) if single_head else result.transpose(1, 2)
    return result.to(output_dtype) if output_dtype else result
