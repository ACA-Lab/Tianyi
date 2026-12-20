"""Run VAREdit 2B with C500 attention and CPU rotary embeddings."""

import torch
from infinity.models import basic

from tianyi.models.varedit.infer import main

apply_rotary = basic.apply_rotary_emb
cpu_grid = {}


def rotate(query, key, schedule, grid, padding, normalized, index, src=True):
    name = str(tuple(schedule))
    if name not in cpu_grid:
        cpu_grid[name] = grid[name].detach().cpu().clone()
    with torch.autocast("cuda", enabled=False):
        rotated = apply_rotary(
            query.cpu(),
            key.cpu(),
            schedule,
            cpu_grid,
            padding,
            normalized,
            index,
            src=src,
        )
    return tuple(tensor.to(query.device) for tensor in rotated)


def attend(query, key, value, scale, tile):
    key = key.bfloat16().float().transpose(-1, -2)
    value = value.float()
    outputs = []
    for block in query.split(256, dim=-2):
        block = block.bfloat16().float()
        peak = numerator = denominator = None
        # Traverse keys in reverse order and round the weights before the value product.
        for start in reversed(range(0, key.size(-1), tile)):
            span = slice(start, start + tile)
            scores = (block @ key[..., span]) * scale
            maximum = scores.amax(dim=-1, keepdim=True)
            if peak is not None:
                maximum = torch.maximum(peak, maximum)
                correction = (peak - maximum).exp()
            weights = (scores - maximum).exp()
            product = weights.bfloat16().float() @ value[..., span, :]
            mass = weights.sum(dim=-1, keepdim=True)
            if peak is not None:
                product = product + numerator * correction
                mass = mass + denominator * correction
            peak, numerator, denominator = maximum, product, mass
        outputs.append((numerator / denominator).bfloat16())
    return torch.cat(outputs, dim=-2)


@torch.autocast("cuda", enabled=False)
def self_attention(query, key, value, scale, dropout_p, attn_mask=None):
    return attend(query, key, value, scale, 64)


@torch.autocast("cuda", enabled=False)
def cross_attention(
    q,
    kv,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p,
    softmax_scale,
):
    queries = cu_seqlens_q.tolist()
    keys = cu_seqlens_k.tolist()
    outputs = []
    for i in range(len(queries) - 1):
        query = q[queries[i] : queries[i + 1]].transpose(0, 1)
        key, value = kv[keys[i] : keys[i + 1]].unbind(1)
        output = attend(
            query, key.transpose(0, 1), value.transpose(0, 1), softmax_scale, len(key)
        )
        outputs.append(output.transpose(0, 1))
    return torch.cat(outputs)


if __name__ == "__main__":
    basic.apply_rotary_emb = rotate
    basic.slow_attn = self_attention
    basic.flash_attn_varlen_kvpacked_func = cross_attention
    main()
