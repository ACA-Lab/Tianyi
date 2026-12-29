"""Map the dense and variable-length TRELLIS attention calls to CANN."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch_npu

_FP32 = ContextVar("trellis_fp32_attention", default=False)


@contextmanager
def fp32_attention():
    token = _FP32.set(True)
    try:
        yield
    finally:
        _FP32.reset(token)


def _sequence(q, k, v):
    # Split only queries so each softmax still sees the complete sequence.
    keys = k.permute(1, 2, 0).contiguous().float()
    values = v.transpose(0, 1).contiguous().float()
    scale = q.size(-1) ** -0.5
    output = []
    for chunk in q.split(512):
        queries = chunk.transpose(0, 1).contiguous().float()
        weights = ((queries @ keys) * scale).softmax(dim=-1)
        output.append((weights @ values).transpose(0, 1).to(q.dtype))
    return torch.cat(output).contiguous()


def _chunked_attention(q, k, v, cu_q, cu_kv):
    if cu_q is None:
        return torch.stack([_sequence(x, y, z) for x, y, z in zip(q, k, v)])

    queries = cu_q.cpu().tolist()
    keys = cu_kv.cpu().tolist()
    return torch.cat(
        [
            _sequence(q[start:end], k[left:right], v[left:right])
            for start, end, left, right in zip(queries, queries[1:], keys, keys[1:])
            if start < end
        ]
    )


def _attention(q, k, v, cu_q=None, cu_kv=None):
    if _FP32.get():
        return _chunked_attention(q, k, v, cu_q, cu_kv)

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
