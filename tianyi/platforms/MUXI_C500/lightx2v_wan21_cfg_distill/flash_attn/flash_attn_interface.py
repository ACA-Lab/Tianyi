"""C500 attention for the Wan VAE and LightX2V's packed DiT sequences."""

import torch
import torch.nn.functional as F


def flash_attn_func(q, k, v, dropout_p=0.0, causal=False, softmax_scale=None):
    if causal or dropout_p:
        raise ValueError("Wan distillation uses non-causal attention without dropout")
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    batch, heads, _, _ = q.shape
    # Bound the FP32 score matrix to 256 MiB while keeping every key visible.
    rows = max(1, min(64, (256 << 20) // (4 * batch * heads * k.size(2))))
    # MACA's public SDPA wrapper dispatches BF16 inputs back to flash_attn_func.
    chunks = [
        F._scaled_dot_product_attention(
            query, k, v, None, dropout_p, causal, scale=softmax_scale
        )
        for query in q.split(rows, dim=2)
    ]
    result = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)
    return result.transpose(1, 2)


def flash_attn_varlen_func(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
):
    queries = cu_seqlens_q.tolist()
    keys = cu_seqlens_k.tolist()
    outputs = []
    for q0, q1, k0, k1 in zip(queries, queries[1:], keys, keys[1:]):
        output = flash_attn_func(q[None, q0:q1], k[None, k0:k1], v[None, k0:k1])
        outputs.append(output.squeeze(0))
    return torch.cat(outputs)
