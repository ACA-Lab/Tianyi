"""FlashVSR block-sparse attention implemented with PyTorch SDPA on C500."""

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

BLOCK_SIZE = 128
BLOCK_BATCH = 24


def padded_blocks(tensor, block_count):
    length, heads, width = tensor.shape
    padding = block_count * BLOCK_SIZE - length
    padded = F.pad(tensor, (0, 0, 0, 0, 0, padding))
    return padded.permute(1, 0, 2).reshape(heads, block_count, BLOCK_SIZE, width)


def block_sparse_attn_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    head_mask_type,
    streaming_info,
    base_blockmask,
    max_seqlen_q_,
    max_seqlen_k_,
    p_dropout,
    deterministic=False,
    softmax_scale=None,
    is_causal=False,
    exact_streaming=False,
    return_attn_probs=False,
):
    if (
        torch.is_grad_enabled()
        or streaming_info is not None
        or p_dropout
        or deterministic
        or is_causal
        or exact_streaming
        or return_attn_probs
    ):
        raise ValueError("FlashVSR C500 attention supports non-causal inference only")

    query_length, heads, dim = q.shape
    key_length = k.shape[0]
    query_blocks = (query_length + BLOCK_SIZE - 1) // BLOCK_SIZE
    key_blocks = (key_length + BLOCK_SIZE - 1) // BLOCK_SIZE
    masks = base_blockmask.reshape(heads * query_blocks, key_blocks)
    counts = masks.sum(-1)
    active = torch.nonzero(counts, as_tuple=False).flatten()
    if active.numel() == 0:
        return torch.zeros_like(q)

    queries = padded_blocks(q, query_blocks)
    keys = padded_blocks(k, key_blocks)
    values = padded_blocks(v, key_blocks)
    output = torch.zeros_like(queries)
    tokens = torch.arange(BLOCK_SIZE, device=q.device)
    scale = dim**-0.5 if softmax_scale is None else softmax_scale

    # Gather only the selected key blocks, keeping their original order.
    with sdpa_kernel(SDPBackend.MATH):
        for block_ids in active.split(BLOCK_BATCH):
            chosen = masks.index_select(0, block_ids)
            width = int(counts.index_select(0, block_ids).max())
            indices = torch.argsort(
                chosen.to(torch.int8), dim=-1, descending=True, stable=True
            )[:, :width]
            head_ids = torch.div(block_ids, query_blocks, rounding_mode="floor")
            query_ids = block_ids.remainder(query_blocks)
            allowed = chosen.gather(1, indices)
            positions = indices[:, :, None] * BLOCK_SIZE + tokens
            valid = (allowed[:, :, None] & (positions < key_length)).flatten(1)
            query = queries[head_ids, query_ids].unsqueeze(1)
            key = keys[head_ids[:, None], indices].reshape(len(block_ids), 1, -1, dim)
            value = values[head_ids[:, None], indices].reshape(
                len(block_ids), 1, -1, dim
            )
            result = F.scaled_dot_product_attention(
                query, key, value, attn_mask=valid[:, None, None, :], scale=scale
            )
            output[head_ids, query_ids] = result.squeeze(1)

    return output.flatten(1, 2)[:, :query_length].transpose(0, 1).contiguous()
