"""Map the dense and variable-length TRELLIS attention calls to CANN."""

import torch_npu


def _attention(q, k, v, cu_q=None, cu_kv=None):
    lengths = {}
    if cu_q is not None:
        # CANN takes the end of each sequence without the leading zero.
        lengths["actual_seq_qlen"] = cu_q[1:].cpu().tolist()
        lengths["actual_seq_kvlen"] = cu_kv[1:].cpu().tolist()
    return torch_npu.npu_fusion_attention(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        q.size(-2),
        "BSND" if cu_q is None else "TND",
        scale=q.size(-1) ** -0.5,
        pre_tockens=2147483647,
        next_tockens=2147483647,
        keep_prob=1.0,
        sparse_mode=0,
        inner_precise=0,
        **lengths,
    )[0]


def flash_attn_func(q, k, v):
    return _attention(q, k, v)


def flash_attn_qkvpacked_func(qkv):
    return _attention(*qkv.unbind(2))


def flash_attn_kvpacked_func(q, kv):
    return _attention(q, *kv.unbind(2))


def flash_attn_varlen_func(q, k, v, cu_q, cu_kv, max_q, max_kv):
    return _attention(q, k, v, cu_q, cu_kv)


def flash_attn_varlen_qkvpacked_func(qkv, cu, max_length):
    return _attention(*qkv.unbind(1), cu, cu)


def flash_attn_varlen_kvpacked_func(q, kv, cu_q, cu_kv, max_q, max_kv):
    return _attention(q, *kv.unbind(1), cu_q, cu_kv)
