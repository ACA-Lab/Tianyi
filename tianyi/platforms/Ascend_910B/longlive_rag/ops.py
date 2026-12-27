"""Attention and UMT5 projections for LongLive-RAG."""

from types import MethodType

import torch
import torch_npu
from torch.nn import functional as F


def attention(q, k, v, k_lens=None, window_size=(-1, -1)):
    if q.size(0) != 1 or tuple(window_size) != (-1, -1):
        raise ValueError("LongLive-RAG expects full attention for one clip")
    if k_lens is not None:
        length = int(k_lens[0])
        k, v = k[:, :length], v[:, :length]
    output = torch_npu.npu_fusion_attention(
        q.to(v.dtype).contiguous(),
        k.to(v.dtype).contiguous(),
        v.contiguous(),
        q.size(2),
        "BSND",
        scale=q.size(-1) ** -0.5,
        keep_prob=1.0,
        pre_tockens=2147483647,
        next_tockens=2147483647,
        inner_precise=0,
    )
    return output[0].to(q.dtype)


def project(layer, x):
    weights = layer.weight.split(4096, dim=0)
    return torch.cat([F.linear(x, weight) for weight in weights], dim=-1)


def split_projection(encoder):
    for layer in encoder.modules():
        if isinstance(layer, torch.nn.Linear) and layer.out_features > 4096:
            if layer.bias is not None:
                raise ValueError("Expected a bias-free UMT5 projection")
            layer.forward = MethodType(project, layer)
