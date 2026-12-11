"""Keep the pinned ComfyUI graph's numerical behavior on MLU590."""

from typing import List, get_args, get_origin, get_type_hints

import torch
from torch.nn import functional as F


def install_schema_compat():
    infer_schema = torch.library.infer_schema

    def compatible_schema(fn, mutates_args=(), **kwargs):
        try:
            hints = get_type_hints(fn)
        except (NameError, TypeError):
            hints = {}
        for name, hint in hints.items():
            if get_origin(hint) is list:
                fn.__annotations__[name] = List[get_args(hint)[0]]
        return infer_schema(fn, mutates_args=mutates_args, **kwargs)

    torch.library.infer_schema = compatible_schema


def install_layout_compat():
    sdpa = F.scaled_dot_product_attention

    def dense_sdpa(query, key, value, *args, **kwargs):
        tensors = (query, key, value)
        if all(t.device.type == "mlu" and t.dtype == torch.bfloat16 for t in tensors):
            if any(t.stride(-1) != 1 for t in tensors):
                query, key, value = (t.contiguous() for t in tensors)
        return sdpa(query, key, value, *args, **kwargs)

    F.scaled_dot_product_attention = dense_sdpa
