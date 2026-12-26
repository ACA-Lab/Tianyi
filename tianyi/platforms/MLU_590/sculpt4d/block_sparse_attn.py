"""Sculpt4D BF16 noncausal block-sparse forward on PyTorch SDPA."""

from collections import defaultdict

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

BLOCK = 128
_cached_mask = None
_cached_version = None
_cached_groups = None


def _groups(mask):
    global _cached_mask, _cached_version, _cached_groups
    source = mask[0, 0]
    if (
        _cached_mask is not None
        and _cached_mask.device == source.device
        and _cached_mask.data_ptr() == source.data_ptr()
        and _cached_mask.shape == source.shape
        and _cached_version == source._version
    ):
        return _cached_groups

    rows = source.to(device="cpu").tolist()
    by_visibility = defaultdict(list)
    for query, row in enumerate(rows):
        if set(row) - {0, 1}:
            raise ValueError("Expected a binary 128-token block mask")
        # The archived CUDA interface reverses the visible column indices.
        visible = tuple(key for key in reversed(range(len(row))) if row[key])
        if not visible:
            raise ValueError(f"Query block {query} has no visible keys")
        by_visibility[visible].append(query)
    offsets = torch.arange(BLOCK)

    def token_indices(blocks):
        return (torch.tensor(blocks)[:, None] * BLOCK + offsets).flatten()

    groups = [
        (token_indices(queries).to(mask.device), token_indices(visible).to(mask.device))
        for visible, queries in by_visibility.items()
    ]
    _cached_mask, _cached_version, _cached_groups = source, source._version, groups
    return groups


def block_sparse_attn_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    head_mask_type,
    streaming_info,
    base_blockmask,
    max_seqlen_q,
    max_seqlen_k,
    p_dropout=0.0,
    deterministic=False,
    softmax_scale=None,
    is_causal=False,
    exact_streaming=False,
    return_attn_probs=False,
):
    if (
        p_dropout
        or deterministic
        or is_causal
        or exact_streaming
        or return_attn_probs
        or streaming_info is not None
    ):
        raise ValueError("Only noncausal BF16 inference without dropout is supported")
    tokens, heads, dim = q.shape
    length = max_seqlen_q
    if (
        dim != 128
        or q.dtype != torch.bfloat16
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or k.shape != q.shape
        or v.shape != q.shape
        or length != max_seqlen_k
        or length <= 0
        or length % BLOCK
        or not tokens
        or tokens % length
    ):
        raise ValueError(
            "Expected equal-length BF16 Q/K/V with head dimension and blocks of 128"
        )
    batches, blocks = tokens // length, length // BLOCK
    if (
        base_blockmask.dtype != torch.int32
        or base_blockmask.shape != (batches, heads, blocks, blocks)
        or head_mask_type.shape != (heads,)
        or cu_seqlens_q.shape != (batches + 1,)
        or cu_seqlens_k.shape != (batches + 1,)
    ):
        raise ValueError("Mask, head metadata or offsets do not match Q/K/V")

    # The upstream call broadcasts the same mask over batch and heads. Check
    # explicit layouts as well, including contiguous masks in the reference test.
    broadcast = base_blockmask
    if any(broadcast.size(axis) > 1 and broadcast.stride(axis) != 0 for axis in (0, 1)):
        if not torch.equal(broadcast, broadcast[:1, :1].expand_as(broadcast)):
            raise ValueError("Sculpt4D requires one shared sparse mask")
    expected_offsets = list(range(0, tokens + 1, length))
    if (
        cu_seqlens_q.tolist() != expected_offsets
        or cu_seqlens_k.tolist() != expected_offsets
        or head_mask_type.tolist() != [1] * heads
    ):
        raise ValueError("Expected equal lengths and all heads in sparse mode")

    query, key, value = (
        tensor.reshape(batches, length, heads, dim).transpose(1, 2)
        for tensor in (q, k, v)
    )
    output = torch.empty_like(query)
    for query_ids, key_ids in _groups(broadcast):
        selected = sdpa(
            query.index_select(2, query_ids),
            key.index_select(2, key_ids),
            value.index_select(2, key_ids),
            scale=softmax_scale,
            is_causal=False,
        )
        output.index_copy_(2, query_ids, selected)
    return output.transpose(1, 2).reshape_as(q)
