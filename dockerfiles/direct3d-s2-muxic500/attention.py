"""Block selection and sparse attention for the 512-resolution Direct3D-S2 model."""

import math

import torch


def _block_scores(q, k, lse, scale):
    """Sum the attention probabilities of query heads sharing each key head."""
    share = q.size(1) // k.size(1)
    scores = q.new_empty((k.size(1), len(q), len(k)), dtype=torch.float32)
    for head in range(k.size(1)):
        heads = slice(head * share, (head + 1) * share)
        keys = k[:, head].T.contiguous()
        for start in range(0, len(q), 2048):
            rows = slice(start, start + 2048)
            queries = q[rows, heads].transpose(0, 1).flatten(0, 1).contiguous()
            logits = torch.mm(queries, keys, out_dtype=torch.float32)
            log_probs = logits.view(share, -1, len(k)) * scale - lse[heads, rows, None]
            scores[head, rows] = log_probs.exp().sum(dim=0)
    return scores


def _offsets(counts):
    return torch.cat([counts.new_zeros(1), counts.cumsum(0)]).int()


def get_block_score(
    q,
    compressed_k,
    lse,
    resolution,
    kernel_stride,
    block_size,
    topk,
    cu_seqlens,
    compressed_cu_seqlens,
    seqlens,
    compressed_seqlens,
    sm_scale=None,
):
    # The 512 model compresses each selection block into one key.
    if kernel_stride != block_size:
        raise ValueError("Direct3D-S2 requires equal compression and selection blocks")
    scale = 1 / math.sqrt(q.feats.size(-1)) if sm_scale is None else sm_scale
    keys = compressed_k.feats
    selected = keys.new_full((keys.size(1), len(q.feats), topk), -1, dtype=torch.int32)
    bins = resolution // block_size
    sizes = []
    queries = cu_seqlens.tolist()
    offsets = compressed_cu_seqlens.tolist()
    for batch, start in enumerate(queries[:-1]):
        rows = slice(start, queries[batch + 1])
        batch_keys = keys[offsets[batch] : offsets[batch + 1]]
        scores = _block_scores(q.feats[rows], batch_keys, lse[:, rows], scale)
        count = min(topk, len(batch_keys))
        selected[:, rows, :count] = scores.topk(count).indices.sort().values

        z, y, x = (q.coords[rows, 1:] // block_size).unbind(1)
        ids = (z * bins + y) * bins + x
        counts = torch.histc(ids.float(), bins=bins**3, min=0, max=bins**3 - 1)
        sizes.append(counts[counts > 0])
    blocks = torch.tensor([len(s) for s in sizes], device=keys.device)
    return selected, _offsets(blocks), _offsets(torch.cat(sizes).long())


def _attend(q, k, v, selected, offsets, scale):
    """Accumulate the online softmax in FP32 in the original 64-key tile order."""
    peak = q.new_full(q.shape[:2], -torch.inf, dtype=torch.float32)
    log_sum = peak.clone()
    output = torch.zeros_like(q, dtype=torch.float32)
    tile = torch.arange(64, device=q.device)
    for ids in selected.unbind(1):
        start = offsets.index_select(0, ids.clamp_min(0).long())
        stop = offsets.index_select(0, (ids + 1).long())
        lengths = stop - start
        for base in range(0, int(lengths.max()), 64):
            columns = tile + base
            valid = columns < lengths[:, None]
            indices = (start[:, None] + columns).masked_fill(~valid, 0).flatten()
            keys = k.index_select(0, indices).view(len(q), 64, -1)
            values = v.index_select(0, indices).view(len(q), 64, -1)
            logits = torch.bmm(
                q, keys.transpose(1, 2).contiguous(), out_dtype=torch.float32
            )
            logits = (logits * scale).masked_fill(~valid[:, None], -torch.inf)

            active = valid.any(-1, keepdim=True)
            new_peak = torch.maximum(peak, logits.max(-1).values)
            probs = torch.exp2(logits - new_peak.unsqueeze(-1))
            probs = probs.masked_fill(~active.unsqueeze(-1), 0)
            decay = torch.where(active, torch.exp2(peak - new_peak), 1.0)
            weighted = torch.bmm(probs.to(v.dtype), values, out_dtype=torch.float32)
            output = output * decay.unsqueeze(-1) + weighted
            total = torch.exp2(log_sum - new_peak) + probs.sum(-1)
            log_sum = torch.where(active, new_peak + total.log2(), log_sum)
            peak = new_peak
    return (output * torch.exp2(peak - log_sum).unsqueeze(-1)).to(q.dtype)


def spatial_selection_attention(
    q,
    k,
    v,
    block_topk,
    cu_seqblocks,
    cu_block_include_tokens,
    block_size,
    cu_seqlens,
    softmax_scale=None,
):
    scale = 1 / math.sqrt(q.size(-1)) if softmax_scale is None else softmax_scale
    scale *= 1.44269504
    share = q.size(1) // k.size(1)
    output = torch.empty_like(q)
    sequences = cu_seqlens.tolist()
    blocks = cu_seqblocks.tolist()
    for batch, start in enumerate(sequences[:-1]):
        end = sequences[batch + 1]
        offsets = cu_block_include_tokens[blocks[batch] : blocks[batch + 1] + 1] - start
        for head in range(k.size(1)):
            heads = slice(head * share, (head + 1) * share)
            for first in range(start, end, 4096):
                rows = slice(first, min(first + 4096, end))
                output[rows, heads] = _attend(
                    q[rows, heads].contiguous(),
                    k[start:end, head],
                    v[start:end, head],
                    block_topk[head, rows],
                    offsets,
                    scale,
                )
    return output
