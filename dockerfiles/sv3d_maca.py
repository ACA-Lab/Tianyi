"""Keep SV3D attention on MetaX C500 within the available memory."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def query_block_attention(query, key, value):
    output = torch.empty_like(query, memory_format=torch.contiguous_format)
    target = output
    if query.ndim == 4:
        query, key, value, target = (
            tensor.transpose(1, 2) for tensor in (query, key, value, target)
        )
    # Each block still attends to every key and value.
    for queries, block in zip(query.split(128, dim=-2), target.split(128, dim=-2)):
        block.copy_(scaled_dot_product_attention(queries, key, value))
    return output
