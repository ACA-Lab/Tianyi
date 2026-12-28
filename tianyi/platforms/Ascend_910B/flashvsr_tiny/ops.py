"""FlashVSR rotary embeddings, tiled block attention and streaming padding."""

import math

import torch
import torch_npu

from tianyi.platforms.Ascend_910B.split_rope import rotate
from tianyi.platforms.Ascend_910B.split_rope import split_table as split_table


def replicate3(x, padding):
    for dim in range(3):
        left, right = padding[2 * dim : 2 * dim + 2]
        if left or right:
            axis = -1 - dim
            length = x.size(axis)
            indices = torch.arange(-left, length + right).clamp_(0, length - 1)
            x = x.index_select(axis, indices.to(x.device))
    return x


def rope_apply(x, freqs, num_heads):
    heads = x.reshape(*x.shape[:2], num_heads, -1)
    return rotate(heads, freqs).flatten(2).to(x.dtype)


def attention_tile(blocks, start, length):
    # FlashVSR selects 128-token blocks. Empty rows must yield zero, not NaN.
    keep = blocks[:, :, start // 128 : (start + length) // 128]
    valid = keep.any(-1, keepdim=True)
    mask = (~keep & valid).unsqueeze(3).unsqueeze(-1)
    mask = mask.expand(-1, -1, -1, 128, -1, 128).flatten(4).flatten(2, 3)
    return mask.contiguous(), valid.repeat_interleave(128, dim=2)


def flash_attention(q, k, v, num_heads, attention_mask=None):
    def heads(x):
        return x.reshape(1, x.size(1), num_heads, -1).transpose(1, 2).contiguous()

    query, key, value = map(heads, (q, k, v))
    tiles = []
    for start in range(0, query.size(2), 2048):
        tile = query[:, :, start : start + 2048].contiguous()
        mask = None
        if attention_mask is not None:
            mask, valid = attention_tile(attention_mask, start, tile.size(2))
        output = torch_npu.npu_fusion_attention(
            tile,
            key,
            value,
            num_heads,
            "BNSD",
            atten_mask=mask,
            scale=1 / math.sqrt(query.size(-1)),
            keep_prob=1.0,
            pre_tockens=2147483647,
            next_tockens=2147483647,
            inner_precise=0,
            sparse_mode=1 if mask is not None else 0,
        )[0]
        if mask is not None:
            output = torch.where(valid, output, 0.0)
        tiles.append(output)
    return torch.cat(tiles, 2).transpose(1, 2).reshape_as(q)
