import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def flash_attn_func(q, k, v):
    import torch_npu

    return torch_npu.npu_fusion_attention(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        q.shape[2],
        "BSND",
        scale=q.shape[-1] ** -0.5,
        keep_prob=1.0,
    )[0]


def rotary(q, k, cos, sin):
    def rotate(x):
        left, right = x.chunk(2, dim=-1)
        half = torch.cat((-right, left), dim=-1)
        return (x * cos.unsqueeze(1) + half * sin.unsqueeze(1)).to(x.dtype)

    return rotate(q), rotate(k)
