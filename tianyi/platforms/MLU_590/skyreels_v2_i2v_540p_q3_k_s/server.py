"""Run SkyReels Wan self-attention one head at a time on MLU590."""

import runpy
import sys

import torch
from torch.nn import functional as F

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.scail_attention import load_eager_kitchen

sdpa = F.scaled_dot_product_attention


def split_heads(query, key, value, *args, **kwargs):
    # RoPE can leave the head dimension strided. Keep the full key sequence.
    q, k, v = (x.contiguous() if x.stride(-1) != 1 else x for x in (query, key, value))
    output = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    for head in range(q.size(1)):
        index = slice(head, head + 1)
        output[:, index] = sdpa(q[:, index], k[:, index], v[:, index], *args, **kwargs)
    return output


def attention(query, key, value, *args, **kwargs):
    mask = kwargs.get("attn_mask", args[0] if args else None)
    if (
        mask is None
        and query.device.type == "mlu"
        and query.dtype == torch.float16
        and query.shape == key.shape == value.shape
        and query.ndim == 4
        and query.shape[1:] == (40, 20280, 128)
    ):
        return split_heads(query, key, value, *args, **kwargs)
    return sdpa(query, key, value, *args, **kwargs)


if __name__ == "__main__":
    set_precision()
    load_eager_kitchen()
    F.scaled_dot_product_attention = attention
    sys.argv[0] = str(COMFY / "main.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
