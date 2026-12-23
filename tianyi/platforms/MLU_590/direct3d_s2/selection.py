"""Block selection and grouped-query attention for the sparse 512 decoder."""

import math

import torch


def _indices(value):
    return [int(i) for i in value.tolist()]


def _require_finite_inputs(**inputs):
    for name, tensor in inputs.items():
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"Nonfinite attention input {name}")


def _dot(left, right):
    if left.dtype != torch.float16 or right.dtype != torch.float16:
        raise ValueError("Expected FP16 attention inputs")
    if left.ndim == right.ndim == 3:
        return torch.bmm(left.float().contiguous(), right.float().contiguous())
    if left.device.type == "cpu":
        return torch.matmul(left.float(), right.float())
    rows = left.reshape(-1, left.shape[-1]).contiguous()
    output = torch.mm(rows, right.contiguous(), out_dtype=torch.float32)
    return output.reshape(*left.shape[:-1], right.shape[-1])


def _validate_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
):
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q/k/v must be [total_tokens, heads, head_dim]")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q/k/v dtype mismatch")
    if cu_q.dtype != torch.int32 or cu_k.dtype != torch.int32:
        raise ValueError("cu_seqlens must be int32")
    if cu_q.numel() != cu_k.numel() or cu_q.numel() < 2:
        raise ValueError("invalid cumulative sequence boundaries")
    boundaries_q = _indices(cu_q)
    boundaries_k = _indices(cu_k)
    if boundaries_q[0] != 0 or boundaries_k[0] != 0:
        raise ValueError("cu_seqlens must start at zero")
    if boundaries_q[-1] != q.shape[0] or boundaries_k[-1] != k.shape[0]:
        raise ValueError("cu_seqlens terminal value does not match tensor length")
    if any(
        boundaries_q[index + 1] <= boundaries_q[index]
        for index in range(len(boundaries_q) - 1)
    ):
        raise ValueError("empty or decreasing query segments are unsupported")
    if any(
        boundaries_k[index + 1] <= boundaries_k[index]
        for index in range(len(boundaries_k) - 1)
    ):
        raise ValueError("empty or decreasing key segments are unsupported")
    if q.shape[1] % k.shape[1] != 0:
        raise ValueError("query heads must be divisible by KV heads")


def _heads(value: torch.Tensor, head_start: int, head_end: int) -> torch.Tensor:
    return value[:, head_start:head_end, :].transpose(0, 1).contiguous()


def gqa_lse_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    scale: float | None = None,
    query_block: int = 128,
    key_block: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_varlen(q, k, v, cu_q, cu_k)
    _require_finite_inputs(q=q, k=k, v=v)
    if query_block <= 0 or key_block <= 0:
        raise ValueError("query/key block sizes must be positive")
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    # The online softmax uses base 2 and keeps both accumulators in FP32.
    scale_log2 = float(scale) * 1.44269504
    ln2 = math.log(2.0)
    share = q.shape[1] // k.shape[1]
    output = torch.zeros_like(q)
    lse = torch.full(
        (q.shape[1], q.shape[0]), float("-inf"), dtype=torch.float32, device=q.device
    )
    cq = _indices(cu_q)
    ck = _indices(cu_k)
    for q_start, q_end, k_start, k_end in zip(cq[:-1], cq[1:], ck[:-1], ck[1:]):
        expanded_k = k[k_start:k_end].repeat_interleave(share, dim=1)
        expanded_v = v[k_start:k_end].repeat_interleave(share, dim=1)
        key_length = k_end - k_start
        key_tiles = math.ceil(key_length / key_block)
        for start in range(q_start, q_end, query_block):
            end = min(q_end, start + query_block)
            qh = _heads(q[start:end], 0, q.shape[1])
            m_i = torch.full(
                qh.shape[:2], float("-inf"), dtype=torch.float32, device=q.device
            )
            lse_i = torch.full_like(m_i, float("-inf"))
            acc_o = torch.zeros(
                (qh.shape[0], qh.shape[1], q.shape[-1]),
                dtype=torch.float32,
                device=q.device,
            )
            for key_tile in range(key_tiles - 1, -1, -1):
                offsets = torch.arange(key_block, dtype=torch.int64, device=q.device)
                positions = key_tile * key_block + offsets
                valid = positions < key_length
                safe_positions = torch.where(
                    valid, positions, torch.zeros_like(positions)
                )
                k_tile = expanded_k.index_select(0, safe_positions)
                v_tile = expanded_v.index_select(0, safe_positions)
                kh = _heads(k_tile, 0, expanded_k.shape[1])
                vh = _heads(v_tile, 0, expanded_v.shape[1])
                logits = _dot(qh, kh.transpose(-2, -1)) * scale_log2
                logits = logits.masked_fill(~valid.view(1, 1, -1), float("-inf"))
                m_ij = torch.maximum(m_i, torch.max(logits, dim=-1).values)
                probabilities = torch.exp2(logits - m_ij.unsqueeze(-1))
                l_ij = probabilities.sum(dim=-1)
                acc_o = acc_o * torch.exp2(m_i - m_ij).unsqueeze(-1)
                probabilities_fp16 = probabilities.to(v.dtype)
                acc_o = acc_o + _dot(probabilities_fp16, vh)
                lse_i = m_ij + torch.log2(torch.exp2(lse_i - m_ij) + l_ij)
                m_i = m_ij
            current = acc_o * torch.exp2(m_i - lse_i).unsqueeze(-1)
            output[start:end] = current.transpose(0, 1)
            lse[:, start:end] = lse_i * ln2
    return output, lse


def attention_scores_from_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    lse: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    scale: float | None = None,
    query_block: int = 128,
) -> torch.Tensor:
    _validate_varlen(q, k, q, cu_q, cu_k)
    _require_finite_inputs(q=q, k=k)
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if lse.dtype != torch.float32 or tuple(lse.shape) != (q.shape[1], q.shape[0]):
        raise ValueError("lse must be float32 [num_q_heads,total_q]")
    share = q.shape[1] // k.shape[1]
    cq = _indices(cu_q)
    ck = _indices(cu_k)
    max_k = max(ck[index + 1] - ck[index] for index in range(len(ck) - 1))
    result = torch.zeros(
        (k.shape[1], q.shape[0], max_k), dtype=torch.float32, device=q.device
    )
    for q_start, q_end, k_start, k_end in zip(cq[:-1], cq[1:], ck[:-1], ck[1:]):
        k_len = k_end - k_start
        for kv_head in range(k.shape[1]):
            qh_start = kv_head * share
            qh_end = qh_start + share
            for start in range(q_start, q_end, query_block):
                end = min(q_end, start + query_block)
                qh = q[start:end, qh_start:qh_end, :].transpose(0, 1)
                kh = k[k_start:k_end, kv_head, :].transpose(0, 1)
                logits = _dot(qh, kh) * float(scale)
                head_lse = lse[qh_start:qh_end, start:end].unsqueeze(-1)
                result[kv_head, start:end, :k_len] = torch.exp(logits - head_lse).sum(
                    dim=0
                )
    return result


def block_topk_from_lse(
    q: torch.Tensor,
    compressed_k: torch.Tensor,
    lse: torch.Tensor,
    q_coords: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    resolution: int = 64,
    kernel_stride: int = 8,
    block_size: int = 8,
    topk: int = 8,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if block_size != kernel_stride:
        raise ValueError("Expected block size and kernel stride of 8")
    scores = attention_scores_from_lse(q, compressed_k, lse, cu_q, cu_k, scale=scale)
    cq = _indices(cu_q)
    ck = _indices(cu_k)
    batch_size = len(cq) - 1
    num_kv_heads = scores.shape[0]
    block_res = resolution // block_size
    block_topk = torch.full(
        (num_kv_heads, q.shape[0], topk), -1, dtype=torch.int32, device=q.device
    )
    seqblocks = []
    block_include_tokens = []
    for batch in range(batch_size):
        q_start, q_end = cq[batch], cq[batch + 1]
        k_start, k_end = ck[batch], ck[batch + 1]
        score_batch = scores[:, q_start:q_end, : k_end - k_start]
        real_topk = min(topk, k_end - k_start)
        selected = score_batch.topk(real_topk, dim=-1).indices.sort(dim=-1).values
        block_topk[:, q_start:q_end, :real_topk] = selected
        block_coords = q_coords[q_start:q_end, 1:] // block_size
        flat = (
            block_coords[:, 0] * block_res**2
            + block_coords[:, 1] * block_res
            + block_coords[:, 2]
        )
        counts = torch.histc(
            flat.float(), bins=block_res**3, min=0, max=block_res**3 - 1
        )
        nonempty_counts = counts[counts > 0]
        seqblocks.append(nonempty_counts.numel())
        block_include_tokens.append(nonempty_counts)
    seqblocks_tensor = torch.tensor(seqblocks, dtype=torch.int64, device=q.device)
    cu_seqblocks = torch.cat(
        [
            torch.zeros(1, dtype=torch.int64, device=q.device),
            torch.cumsum(seqblocks_tensor, 0),
        ]
    ).to(torch.int32)
    included = (
        torch.cat(block_include_tokens)
        if block_include_tokens
        else torch.empty(0, device=q.device)
    )
    cu_block_include_tokens = torch.cat(
        [
            torch.zeros(1, dtype=torch.int64, device=q.device),
            torch.cumsum(included.to(torch.int64), 0),
        ]
    ).to(torch.int32)
    return block_topk, cu_seqblocks, cu_block_include_tokens, scores


def spatial_selection_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_topk: torch.Tensor,
    cu_seqblocks: torch.Tensor,
    cu_block_include_tokens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float | None = None,
    query_block: int = 1024,
    key_block: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("selection attention requires identical q/k/v token lengths")
    if k.shape[1] != v.shape[1]:
        raise ValueError("selection attention requires identical KV-head counts")
    if (
        block_topk.dtype != torch.int32
        or cu_seqblocks.dtype != torch.int32
        or cu_block_include_tokens.dtype != torch.int32
    ):
        raise ValueError("selection index/cu tensors must be int32")
    _require_finite_inputs(q=q, k=k, v=v)
    cq = _indices(cu_seqlens)
    cblk = _indices(cu_seqblocks)
    output = torch.zeros_like(q)
    lse = torch.full(
        (q.shape[1], q.shape[0]), float("-inf"), dtype=torch.float32, device=q.device
    )
    share = q.shape[1] // k.shape[1]
    topk = block_topk.shape[-1]
    # The online softmax uses base 2 and keeps both accumulators in FP32.
    scale_log2 = float(scale) * 1.44269504
    ln2 = math.log(2.0)
    for batch in range(len(cq) - 1):
        q_start, q_end = cq[batch], cq[batch + 1]
        k_start, k_end = q_start, q_end
        block_start = cblk[batch]
        block_len = cblk[batch + 1] - block_start
        block_starts = cu_block_include_tokens[block_start : block_start + block_len]
        block_ends = cu_block_include_tokens[
            block_start + 1 : block_start + block_len + 1
        ]
        for kv_head in range(k.shape[1]):
            qh_start = kv_head * share
            qh_end = qh_start + share
            for chunk_start in range(q_start, q_end, query_block):
                chunk_end = min(q_end, chunk_start + query_block)
                qg = q[chunk_start:chunk_end, qh_start:qh_end, :].contiguous()
                query_rows = chunk_end - chunk_start
                m_i = torch.full(
                    (query_rows, share),
                    float("-inf"),
                    dtype=torch.float32,
                    device=q.device,
                )
                lse_i = torch.full_like(m_i, float("-inf"))
                acc_o = torch.zeros(
                    (query_rows, share, q.shape[-1]),
                    dtype=torch.float32,
                    device=q.device,
                )
                valid_token_counts = torch.zeros(
                    (query_rows,), dtype=torch.int64, device=q.device
                )

                all_ids = block_topk[kv_head, chunk_start:chunk_end].contiguous()
                population = (all_ids >= 0) & (all_ids < block_len)
                flat_ids = (
                    torch.where(population, all_ids, torch.zeros_like(all_ids))
                    .reshape(-1)
                    .long()
                )
                counts = (
                    (block_ends - block_starts)
                    .index_select(0, flat_ids)
                    .view_as(all_ids)
                )
                limits = (
                    torch.where(population, counts, torch.zeros_like(counts))
                    .amax(dim=0)
                    .cpu()
                    .tolist()
                )
                deferred_bad = torch.zeros((), device=q.device, dtype=torch.bool)
                for slot in range(topk):
                    ids = block_topk[kv_head, chunk_start:chunk_end, slot]
                    valid_ids = (ids >= 0) & (ids < block_len)
                    safe_ids = torch.where(valid_ids, ids, torch.zeros_like(ids)).long()
                    starts = block_starts.index_select(0, safe_ids) - k_start
                    ends = block_ends.index_select(0, safe_ids) - k_start
                    lengths = torch.where(
                        valid_ids,
                        (ends - starts).clamp_min(0),
                        torch.zeros_like(starts),
                    )
                    max_len = int(limits[slot])
                    if max_len <= 0:
                        continue

                    for b_j in range(0, max_len, key_block):
                        offsets = (
                            torch.arange(key_block, dtype=torch.int64, device=q.device)
                            + b_j
                        )
                        valid = valid_ids.unsqueeze(-1) & (
                            offsets.view(1, -1) < lengths.unsqueeze(-1)
                        )
                        selected = torch.where(
                            valid,
                            starts.unsqueeze(-1) + offsets.view(1, -1),
                            torch.zeros_like(offsets).view(1, -1),
                        )
                        kg = k[k_start:k_end, kv_head, :].index_select(
                            0, selected.reshape(-1)
                        )
                        vg = v[k_start:k_end, kv_head, :].index_select(
                            0, selected.reshape(-1)
                        )
                        kg = kg.reshape(query_rows, key_block, k.shape[-1])
                        vg = vg.reshape(query_rows, key_block, v.shape[-1])
                        logits = _dot(qg, kg.transpose(-2, -1)) * scale_log2
                        logits = logits.masked_fill(~valid.unsqueeze(1), float("-inf"))
                        valid_rows = valid.any(dim=-1)
                        nonfinite_valid = (~torch.isfinite(logits)) & valid.unsqueeze(1)
                        deferred_bad |= nonfinite_valid.any()
                        valid_token_counts += valid.sum(dim=-1)
                        m_ij = torch.maximum(m_i, torch.max(logits, dim=-1).values)
                        p = torch.exp2(logits - m_ij.unsqueeze(-1))
                        p = torch.where(
                            valid_rows[:, None, None], p, torch.zeros_like(p)
                        )
                        l_ij = p.sum(dim=-1)
                        acc_scale = torch.where(
                            valid_rows[:, None],
                            torch.exp2(m_i - m_ij),
                            torch.ones_like(m_i),
                        )
                        acc_o = acc_o * acc_scale.unsqueeze(-1)
                        p_fp16 = p.to(v.dtype)
                        acc_o = acc_o + _dot(p_fp16, vg)
                        lse_candidate = m_ij + torch.log2(
                            torch.exp2(lse_i - m_ij) + l_ij
                        )
                        lse_i = torch.where(valid_rows[:, None], lse_candidate, lse_i)
                        m_i = torch.where(valid_rows[:, None], m_ij, m_i)

                if deferred_bad.item():
                    raise ValueError("Nonfinite logits in selected blocks")
                if (valid_token_counts == 0).any().item():
                    raise ValueError("No tokens in selected blocks")
                current = acc_o * torch.exp2(m_i - lse_i).unsqueeze(-1)
                output[chunk_start:chunk_end, qh_start:qh_end, :] = current.to(q.dtype)
                lse[qh_start:qh_end, chunk_start:chunk_end] = (lse_i * ln2).transpose(
                    0, 1
                )
    return output, lse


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
    result = block_topk_from_lse(
        q.feats,
        compressed_k.feats,
        lse,
        q.coords,
        cu_seqlens,
        compressed_cu_seqlens,
        resolution=resolution,
        kernel_stride=kernel_stride,
        block_size=block_size,
        topk=topk,
        scale=sm_scale,
    )
    return result[:3]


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
    output, _ = spatial_selection_attention_forward(
        q,
        k,
        v,
        block_topk,
        cu_seqblocks,
        cu_block_include_tokens,
        cu_seqlens,
        scale=softmax_scale,
    )
    return output
