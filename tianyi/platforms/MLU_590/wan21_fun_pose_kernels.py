"""MLU device operations for the Wan-Fun pose pipeline."""

import torch


def flash_varlen(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
):
    if dropout_p or causal or tuple(window_size) != (-1, -1) or deterministic:
        raise ValueError("Wan-Fun uses global non-causal attention")
    if not (
        q.device.type == k.device.type == v.device.type == "mlu"
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
    ):
        raise ValueError("Expected BF16 MLU attention tensors")
    q_offsets = cu_seqlens_q.cpu().tolist()
    k_offsets = cu_seqlens_k.cpu().tolist()
    if (
        len(q_offsets) != len(k_offsets)
        or q_offsets[0] != 0
        or k_offsets[0] != 0
        or q_offsets[-1] != len(q)
        or k_offsets[-1] != len(k)
        or len(k) != len(v)
    ):
        raise ValueError("Invalid packed attention offsets")

    fused = torch.ops.aten._scaled_dot_product_fused_attention_overrideable
    outputs = []
    for qs, qe, ks, ke in zip(
        q_offsets[:-1], q_offsets[1:], k_offsets[:-1], k_offsets[1:], strict=True
    ):
        if not (0 < qe - qs <= max_seqlen_q and 0 < ke - ks <= max_seqlen_k):
            raise ValueError("Invalid packed attention sequence length")
        query = q[qs:qe].transpose(0, 1).unsqueeze(0).contiguous()
        key = k[ks:ke].transpose(0, 1).unsqueeze(0).contiguous()
        value = v[ks:ke].transpose(0, 1).unsqueeze(0).contiguous()
        attended = fused(query, key, value, scale=softmax_scale)[0]
        outputs.append(attended.squeeze(0).transpose(0, 1).contiguous())
    return torch.cat(outputs)


def keep_position_math_on_cpu(wan):
    original_rope = wan.rope_apply
    original_sinusoid = wan.sinusoidal_embedding_1d

    def rope(x, grid_sizes, freqs):
        if freqs.dtype != torch.complex128 or freqs.device.type != "cpu":
            raise ValueError("Expected the original complex128 CPU frequencies")
        return original_rope(x.cpu(), grid_sizes.cpu(), freqs).to(x.device)

    def sinusoid(dim, positions):
        embedding = original_sinusoid(dim, positions.cpu())
        # Preserve FP64 computation before the projection's original FP32 cast.
        return embedding.float().to(positions.device)

    wan.rope_apply = rope
    wan.sinusoidal_embedding_1d = sinusoid
