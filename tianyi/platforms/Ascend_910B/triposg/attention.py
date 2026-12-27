"""Accumulate TripoSG attention in FP32, keeping the full key and value sequences."""

import torch
import torch.nn.functional as F


def sdpa32(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False):
    if query.dtype != torch.float16 or dropout_p or is_causal:
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask, dropout_p, is_causal
        )

    with torch.autocast(device_type=query.device.type, enabled=False):
        scale = query.shape[-1] ** -0.5
        keys = key.float().transpose(-1, -2)
        values = value.float()
        outputs = []
        for start in range(0, query.shape[-2], 512):
            chunk = query[..., start : start + 512, :]
            logits = (chunk.float() @ keys) * scale
            mask = attn_mask
            if mask is not None:
                if mask.ndim >= 2 and mask.shape[-2] != 1:
                    mask = mask[..., start : start + 512, :]
                if mask.dtype == torch.bool:
                    logits.masked_fill_(~mask, -torch.inf)
                else:
                    logits = logits + mask.float()
            weights = logits.softmax(-1)
            if mask is not None:
                empty = torch.isneginf(logits).all(-1, keepdim=True)
                weights = torch.where(empty, 0.0, weights)
            outputs.append((weights @ values).to(query.dtype))
        return torch.cat(outputs, dim=-2)
