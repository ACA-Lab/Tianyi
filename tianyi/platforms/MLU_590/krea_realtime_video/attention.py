"""Refresh the Wan KV cache and apply complex128 rotary embeddings."""

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.wan_rotary import cached_rotation

rotate = cached_rotation()


class HostFrequencies:
    # Group offloading moves tensor arguments to the MLU, which lacks complex128.
    def __init__(self, table):
        self.table = table


def apply_rotary(x, grid_sizes, freqs, start_frame=0):
    return rotate(x, grid_sizes.cpu(), freqs.table, start_frame)


def refresh(*, query, key, value, block_mask, kernel_options):
    # Slice only the queries. Each row still attends to the full padded block.
    output = torch.empty_like(query)
    for start in range(0, query.size(2), 512):
        rows = slice(start, start + 512)
        output[:, :, rows] = F.scaled_dot_product_attention(
            query[:, :, rows], key, value, attn_mask=block_mask[None, None, rows]
        )
    return output
