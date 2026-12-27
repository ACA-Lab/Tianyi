import torch
import torch_npu
from torch.nn import functional as F


def flash_attention(
    q,
    k,
    v,
    num_heads,
    compatibility_mode=False,
    attn_mask=None,
    window_size=(-1, -1),
    return_attn_probs=False,
):
    if return_attn_probs:
        raise ValueError("Kairos inference does not return attention probabilities")
    q, k, v = [a.transpose(1, 2).contiguous() for a in (q, k, v)]
    left, right = window_size
    if left < 0:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask).transpose(
            1, 2
        )
    if q.shape != k.shape or attn_mask is not None:
        raise ValueError(
            "Window attention requires equal query and key lengths and no external mask"
        )
    # Use the Ascend fused band mask for equal query/key lengths.
    triangular = torch.ones(2048, 2048, dtype=torch.bool, device=q.device).triu(1)
    out = torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        num_heads,
        "BNSD",
        scale=q.shape[-1] ** -0.5,
        atten_mask=triangular,
        pre_tockens=left,
        next_tockens=right,
        sparse_mode=4,
        keep_prob=1.0,
    )[0]
    return out.transpose(1, 2)


def rope_apply(x, freqs, num_heads):
    b, t, _ = x.shape
    u, v = x.view(b, t, num_heads, -1, 2).float().unbind(-1)
    c, s = torch.view_as_real(freqs).float().to(x.device).unbind(-1)
    return torch.stack((u * c - v * s, v * c + u * s), -1).flatten(2).to(x.dtype)


def rope_apply_for3d(x, num_frames, freqs, num_heads):
    return rope_apply(x, freqs, num_heads)
