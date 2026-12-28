"""Compressed and selected-block attention for the Direct3D-S2 sparse decoder."""

import math

import torch


def _dot(left, right):
    return torch.matmul(left.float(), right.float())


def _segments(cu_q, cu_k):
    q, k = cu_q.tolist(), cu_k.tolist()
    return zip(q[:-1], q[1:], k[:-1], k[1:], strict=True)


def _heads(x):
    return x.transpose(0, 1).contiguous()


def compressed_attention(q, k, v, cu_q, cu_k):
    share = q.shape[1] // k.shape[1]
    scale = (1 / math.sqrt(q.shape[-1])) * 1.44269504
    output = torch.zeros_like(q)
    lse = q.new_full((q.shape[1], q.shape[0]), -math.inf, dtype=torch.float32)
    # Match the reverse traversal of 128-key tiles in FlashAttention.
    for left, right, start, end in _segments(cu_q, cu_k):
        keys = k[start:end].repeat_interleave(share, dim=1)
        values = v[start:end].repeat_interleave(share, dim=1)
        for first in range(left, right, 2048):
            last = min(first + 2048, right)
            queries = _heads(q[first:last])
            peak = lse.new_full(queries.shape[:2], -math.inf)
            logsum = torch.full_like(peak, -math.inf)
            total = lse.new_zeros(queries.shape)
            for tile in reversed(range(0, len(keys), 128)):
                positions = torch.arange(128, device=q.device) + tile
                valid = positions < len(keys)
                indices = torch.where(valid, positions, torch.zeros_like(positions))
                kh = _heads(keys.index_select(0, indices))
                vh = _heads(values.index_select(0, indices))
                logits = _dot(queries, kh.transpose(-2, -1)) * scale
                logits = logits.masked_fill(~valid.view(1, 1, -1), -math.inf)
                new_peak = torch.maximum(peak, torch.max(logits, dim=-1).values)
                probs = torch.exp2(logits - new_peak.unsqueeze(-1))
                total = total * torch.exp2(peak - new_peak).unsqueeze(-1)
                total = total + _dot(probs.to(v.dtype), vh)
                logsum = new_peak + torch.log2(
                    torch.exp2(logsum - new_peak) + probs.sum(-1)
                )
                peak = new_peak
            result = total * torch.exp2(peak - logsum).unsqueeze(-1)
            output[first:last] = result.transpose(0, 1)
            lse[:, first:last] = logsum * math.log(2)
    return output, lse


def _block_scores(q, k, lse, cu_q, cu_k, scale):
    share = q.shape[1] // k.shape[1]
    max_length = max(end - start for _, _, start, end in _segments(cu_q, cu_k))
    scores = lse.new_zeros(k.shape[1], len(q), max_length)
    for left, right, start, end in _segments(cu_q, cu_k):
        for head in range(k.shape[1]):
            heads = slice(head * share, (head + 1) * share)
            keys = k[start:end, head].transpose(0, 1)
            for first in range(left, right, 2048):
                last = min(first + 2048, right)
                queries = q[first:last, heads].transpose(0, 1)
                logits = _dot(queries, keys) * float(scale)
                normalizer = lse[heads, first:last].unsqueeze(-1)
                scores[head, first:last, : end - start] = torch.exp(
                    logits - normalizer
                ).sum(0)
    return scores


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
    if kernel_stride != block_size:
        raise ValueError("Selection blocks must match the compression stride")
    if sm_scale is None:
        sm_scale = 1 / math.sqrt(q.feats.shape[-1])
    scores = _block_scores(
        q.feats, compressed_k.feats, lse, cu_seqlens, compressed_cu_seqlens, sm_scale
    )
    selected = scores.new_full((*scores.shape[:2], topk), -1, dtype=torch.int32)
    side = resolution // block_size
    counts = []
    for left, right, start, end in _segments(cu_seqlens, compressed_cu_seqlens):
        n = min(topk, end - start)
        segment = scores[:, left:right, : end - start]
        selected[:, left:right, :n] = (
            segment.topk(n, dim=-1).indices.sort(dim=-1).values
        )
        cells = q.coords[left:right, 1:] // block_size
        flat = cells[:, 0] * side**2 + cells[:, 1] * side + cells[:, 2]
        sizes = torch.bincount(flat.cpu().long(), minlength=side**3)
        counts.append(sizes[sizes > 0].to(q.device))

    def cumulative(lengths):
        return torch.cat((lengths.new_zeros(1), lengths.cumsum(0))).int()

    blocks = torch.tensor(
        [len(row) for row in counts], dtype=torch.int64, device=q.device
    )
    return selected, cumulative(blocks), cumulative(torch.cat(counts))


def _selected_tiles(ids, boundaries):
    # Read selected blocks in top-k order. A negative id marks a padded slot.
    for slot in range(ids.shape[1]):
        indices = ids[:, slot]
        valid = (indices >= 0) & (indices < len(boundaries) - 1)
        safe = torch.where(valid, indices, torch.zeros_like(indices)).long()
        starts = boundaries[:-1].index_select(0, safe)
        ends = boundaries[1:].index_select(0, safe)
        lengths = torch.where(
            valid, (ends - starts).clamp_min(0), torch.zeros_like(starts)
        )
        for first in range(0, int(lengths.max().item()), 64):
            columns = torch.arange(64, device=indices.device) + first
            mask = valid[:, None] & (columns[None, :] < lengths[:, None])
            selected = torch.where(
                mask, starts[:, None] + columns, torch.zeros_like(columns)
            )
            yield selected, mask


def _attend_selected(q, k, v, ids, boundaries, scale):
    peak = q.new_full(q.shape[:2], -math.inf, dtype=torch.float32)
    logsum = torch.full_like(peak, -math.inf)
    total = q.new_zeros(q.shape, dtype=torch.float32)
    for selected, mask in _selected_tiles(ids, boundaries):
        keys = k.index_select(0, selected.flatten()).reshape(
            *selected.shape, k.shape[-1]
        )
        values = v.index_select(0, selected.flatten()).reshape(
            *selected.shape, v.shape[-1]
        )
        logits = _dot(q, keys.transpose(-2, -1)) * scale
        logits = logits.masked_fill(~mask.unsqueeze(1), -math.inf)
        valid = mask.any(-1, keepdim=True)
        new_peak = torch.maximum(peak, torch.max(logits, dim=-1).values)
        probs = torch.exp2(logits - new_peak.unsqueeze(-1))
        # Padded rows keep their previous softmax state, even before the first tile.
        probs = torch.where(valid.unsqueeze(-1), probs, torch.zeros_like(probs))
        update = torch.where(valid, torch.exp2(peak - new_peak), torch.ones_like(peak))
        total = total * update.unsqueeze(-1) + _dot(probs.to(v.dtype), values)
        candidate = new_peak + torch.log2(torch.exp2(logsum - new_peak) + probs.sum(-1))
        logsum = torch.where(valid, candidate, logsum)
        peak = torch.where(valid, new_peak, peak)
    if not torch.isfinite(logsum).all():
        raise ValueError("No finite attention score for a selected block")
    return total * torch.exp2(peak - logsum).unsqueeze(-1)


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
    share = q.shape[1] // k.shape[1]
    if softmax_scale is None:
        softmax_scale = 1 / math.sqrt(q.shape[-1])
    scale = float(softmax_scale) * 1.44269504
    out = torch.zeros_like(q)
    for left, right, start, end in _segments(cu_seqlens, cu_seqblocks):
        boundaries = cu_block_include_tokens[start : end + 1] - left
        for head in range(k.shape[1]):
            heads = slice(head * share, (head + 1) * share)
            for first in range(left, right, 4096):
                last = min(first + 4096, right)
                out[first:last, heads] = _attend_selected(
                    q[first:last, heads].contiguous(),
                    k[left:right, head],
                    v[left:right, head],
                    block_topk[head, first:last],
                    boundaries,
                    scale,
                ).to(q.dtype)
    return out
