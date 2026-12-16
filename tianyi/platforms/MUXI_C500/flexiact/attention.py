"""Apply FlexiAct's additive mask in blocks of 256 queries."""

import torch
import torch.nn.functional as F


def weighted_attention(query, key, value, mask):
    if mask is None:
        return F.scaled_dot_product_attention(query, key, value)

    with torch.autocast(device_type=query.device.type, enabled=False):
        keys = key.float().transpose(-1, -2)
        values = value.float()
        scale = query.size(-1) ** -0.5
        output = torch.empty_like(query)
        for start in range(0, query.size(-2), 256):
            rows = slice(start, start + 256)
            scores = query[..., rows, :].float() @ keys
            scores.mul_(scale).add_(mask[..., rows, :].float())
            output[..., rows, :] = scores.softmax(-1) @ values
            del scores
    return output
