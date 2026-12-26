"""Run HiDream's BSHD attention calls with native MLU SDPA."""

from torch.nn.functional import scaled_dot_product_attention


def flash_attn_func(q, k, v, softmax_scale=None, causal=False):
    q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
    groups = q.size(1) // k.size(1)
    if groups != 1:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    return (
        scaled_dot_product_attention(q, k, v, is_causal=causal, scale=softmax_scale)
        .transpose(1, 2)
        .contiguous()
    )
