"""Adapt the Transformers 4.51 Qwen2.5-VL attention calls to torch_npu."""

import math

from transformers import modeling_flash_attention_utils as attention
from transformers.integrations import npu_flash_attention as npu
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as vision


def varlen(q, k, v, cu_q, cu_k, max_q, max_k):
    # The NPU kernel takes cumulative lengths without the two CUDA maxima.
    return npu.npu_flash_attn_varlen_func(
        q,
        k,
        v,
        cu_q,
        cu_k,
        dropout_p=0.0,
        softmax_scale=1 / math.sqrt(q.size(-1)),
        causal=False,
    )


def dense(q, k, v, dropout_p=0.0, softmax_scale=None, **kwargs):
    if softmax_scale is None:
        softmax_scale = 1 / math.sqrt(q.size(-1))
    return npu.npu_flash_attn_func(q, k, v, dropout_p, softmax_scale, **kwargs)


def install():
    vision.apply_rotary_pos_emb_flashatt = vision.apply_rotary_pos_emb_vision
    vision.flash_attn_varlen_func = varlen
    attention.flash_attn_func = dense
