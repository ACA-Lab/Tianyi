"""Exact query-axis tiling of the author's FP32 attention on MLU."""

import torch


def chunked_attention(attn, query, key, value, attention_mask, chunk_size=128):
    assert query.device.type == key.device.type == value.device.type == "mlu"
    q, k, v = query.float(), key.float(), value.float()
    result = torch.empty(
        (q.shape[0], q.shape[1], v.shape[2]), device=q.device, dtype=v.dtype
    )
    for start in range(0, q.shape[1], chunk_size):
        end = min(start + chunk_size, q.shape[1])
        mask = attention_mask
        if mask is not None and mask.shape[-2] != 1:
            assert mask.shape[-2] == q.shape[1]
            mask = mask[..., start:end, :]
        scores = attn.get_attention_scores(q[:, start:end], k, mask)
        result[:, start:end] = torch.bmm(scores, v)
    return result.to(value.dtype)
