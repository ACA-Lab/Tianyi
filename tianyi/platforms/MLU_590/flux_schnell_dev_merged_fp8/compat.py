"""Adapt BF16 scaled dot-product attention to MLU590 tensor layout."""

import torch
from torch.nn import functional as F


def install_layout_compat():
    sdpa = F.scaled_dot_product_attention

    def dense_sdpa(query, key, value, *args, **kwargs):
        tensors = (query, key, value)
        if all(t.device.type == "mlu" and t.dtype == torch.bfloat16 for t in tensors):
            if any(t.stride(-1) != 1 for t in tensors):
                query, key, value = (t.contiguous() for t in tensors)
        return sdpa(query, key, value, *args, **kwargs)

    F.scaled_dot_product_attention = dense_sdpa
