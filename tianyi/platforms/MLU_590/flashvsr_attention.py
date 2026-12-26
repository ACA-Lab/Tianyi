"""Apply the official per-head LCSA block selection using PyTorch SDPA."""

from collections import defaultdict

import torch
from torch.nn.functional import scaled_dot_product_attention

BLOCK_SIZE = 128


def check_int32_block_bounds(batch, heads, query_blocks, key_blocks):
    # Include the row-ID divisor, the K-block sentinel and both flat ranges.
    batch_heads = batch * heads
    maximum = max(
        query_blocks,
        key_blocks,
        batch_heads * query_blocks - 1,
        batch_heads * key_blocks - 1,
    )
    if maximum > torch.iinfo(torch.int32).max:
        raise ValueError("LCSA flattened block indices exceed the signed int32 range")


def block_attention(q, k, v, block_mask):
    """Accept B,H,T,D tensors and a B,H,Q-block,K-block boolean mask."""
    batch, heads, query_tokens, head_dim = q.shape
    key_tokens = k.shape[-2]
    query_blocks, query_tail = divmod(query_tokens, BLOCK_SIZE)
    key_blocks, key_tail = divmod(key_tokens, BLOCK_SIZE)
    if (
        query_tail
        or key_tail
        or k.shape != (batch, heads, key_tokens, head_dim)
        or v.shape != k.shape
        or block_mask.shape != (batch, heads, query_blocks, key_blocks)
        or block_mask.dtype != torch.bool
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or q.device != k.device
        or q.device != v.device
        or q.device != block_mask.device
    ):
        raise ValueError(
            "Invalid LCSA inputs for the official Tiny 128-token block layout"
        )
    check_int32_block_bounds(batch, heads, query_blocks, key_blocks)

    mask_rows = block_mask.flatten(0, 2)
    # Transfer only per-row block counts for grouping. Q/K/V and block mask
    # indices stay on their original device throughout attention.
    groups = defaultdict(list)
    for row, count in enumerate(mask_rows.sum(dim=-1, dtype=torch.int32).tolist()):
        if count:
            groups[count].append(row)

    queries = q.reshape(-1, BLOCK_SIZE, head_dim)
    keys = k.reshape(-1, BLOCK_SIZE, head_dim)
    values = v.reshape(-1, BLOCK_SIZE, head_dim)
    result = torch.zeros_like(queries)
    key_index = torch.arange(key_blocks, device=q.device, dtype=torch.int32)
    for count, rows in groups.items():
        # Bound the sum of selected blocks per SDPA call and preserve one
        # softmax over all selected K/V tokens for each query tile.
        rows_per_call = min(32, max(1, 128 // count))
        for offset in range(0, len(rows), rows_per_call):
            row_number = torch.tensor(
                rows[offset : offset + rows_per_call],
                dtype=torch.int32,
                device=q.device,
            )
            row_index = row_number.to(torch.long)
            selected = mask_rows.index_select(0, row_index)
            ordered = (
                torch.where(selected, key_index, key_blocks)
                .sort(dim=-1, stable=True)
                .values
            )
            head_start = (
                torch.div(row_number, query_blocks, rounding_mode="floor") * key_blocks
            )
            # Exactly count real block IDs precede the sentinel in each row.
            packed_indices = (
                (head_start[:, None] + ordered[:, :count]).flatten().to(torch.long)
            )
            packed_shape = (len(row_index), 1, count * BLOCK_SIZE, head_dim)
            out = scaled_dot_product_attention(
                queries.index_select(0, row_index).unsqueeze(1),
                keys.index_select(0, packed_indices).reshape(packed_shape),
                values.index_select(0, packed_indices).reshape(packed_shape),
                dropout_p=0.0,
                is_causal=False,
            )
            result.index_copy_(0, row_index, out.squeeze(1))
    return result.reshape_as(q)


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
    dropout_p,
    *,
    deterministic,
    softmax_scale,
    is_causal,
    exact_streaming,
    return_attn_probs,
):
    """Replace the CUDA call made by the frozen Tiny block-sparse branch."""
    if (
        q.dim() != 3
        or k.dim() != 3
        or cu_seqlens_q.numel() != 2
        or cu_seqlens_k.numel() != 2
        or base_blockmask.shape[0] != 1
        or head_mask_type.numel() != q.shape[1]
        or streaming_info is not None
        or max_seqlen_q != q.shape[0]
        or max_seqlen_k != k.shape[0]
        or dropout_p
        or deterministic
        or softmax_scale is not None
        or is_causal
        or exact_streaming
        or return_attn_probs
        or q.dtype != torch.bfloat16
        or q.device.type != "mlu"
    ):
        raise ValueError(
            "Unexpected CUDA extension arguments for the official Tiny MLU route"
        )

    x = block_attention(
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
        base_blockmask,
    )
    return x.squeeze(0).transpose(0, 1).contiguous()
