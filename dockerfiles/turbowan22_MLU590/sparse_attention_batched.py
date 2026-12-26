"""Batch independent SLA queries without changing the online softmax order."""

import math

import torch
import torch.nn.functional as F


def sparse_forward_batched(q, k, v, lookup, BLKQ, BLKK, query_blocks_per_chunk=4):
    batch, heads, length, dim = q.shape
    groups = batch * heads
    q, k, v = (x.reshape(groups, length, dim) for x in (q, k, v))
    lookup = lookup.flatten(0, 1)
    head = torch.arange(groups, device=q.device)[:, None, None]
    offsets = torch.arange(BLKK, device=q.device)[None, None, :]
    q = F.pad(q, (0, 0, 0, (-length) % BLKQ)).reshape(groups, -1, BLKQ, dim)
    output = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    scale = math.log2(math.e) / math.sqrt(dim)
    for start in range(0, q.size(1), query_blocks_per_chunk):
        end = min(q.size(1), start + query_blocks_per_chunk)
        query = q[:, start:end].reshape(-1, BLKQ, dim).float()
        numerator = torch.zeros_like(query)
        maximum = torch.full_like(query[..., 0], -torch.inf)
        total = torch.zeros_like(maximum)
        choice = lookup[:, start:end].permute(2, 0, 1).contiguous()
        position = choice[..., None] * BLKK + offsets
        validity = (position < length).view(len(choice), -1, BLKK)
        indices = position.clamp(max=length - 1)
        del position
        for index, valid in zip(indices.unbind(), validity.unbind()):
            keys = k[head, index].reshape(-1, BLKK, dim).float()
            values = v[head, index].reshape(-1, BLKK, dim).float()
            logits = (query @ keys.transpose(-1, -2)) * scale
            logits = logits.masked_fill(~valid[:, None, :], -torch.inf)
            updated = torch.maximum(maximum, logits.amax(dim=-1))
            p = torch.exp2(logits - updated[..., None])
            rescale = torch.exp2(maximum - updated)
            numerator = numerator * rescale[..., None] + p.to(v.dtype).float() @ values
            total = total * rescale + p.sum(dim=-1)
            maximum = updated
        output[:, start:end] = (numerator / total[..., None]).reshape(
            groups, end - start, BLKQ, dim
        )
    return output.reshape(batch, heads, -1, dim)[..., :length, :].contiguous()
