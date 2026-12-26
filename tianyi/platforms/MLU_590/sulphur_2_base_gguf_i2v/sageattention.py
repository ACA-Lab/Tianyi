"""Apply the SM80 SageAttention scale groups before FP16 attention on MLU."""

import torch
from torch.nn import functional as F


def quantize(x, *, query):
    batch, heads, length, width = x.shape
    # Each query lane holds one row. Key lanes pair adjacent rows.
    block, lanes, pair = (32, 8, 1) if query else (64, 4, 2)
    groups = F.pad(x, (0, 0, 0, -length % block)).float()
    groups = groups.reshape(batch, heads, -1, block // 8, lanes, width * pair)
    scale = groups.abs().amax(dim=(3, 5), keepdim=True) / 127 + 1e-7
    values = groups / scale
    codes = (values + torch.where(values >= 0, 0.5, -0.5)).to(torch.int8)
    restored = (codes.float() * scale).reshape(batch, heads, -1, width)
    return restored[:, :, :length].half()


def sageattn(q, k, v, tensor_layout="HND", is_causal=False, attn_mask=None):
    if tensor_layout not in ("HND", "NHD") or is_causal:
        raise ValueError("Sulphur expects noncausal HND or NHD attention")
    if tensor_layout == "NHD":
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    # The SM80 auto path does not pass a mask to its fused kernel.
    query = quantize(q, query=True)
    key = quantize(k - k.mean(2, keepdim=True), query=False)
    result = F.scaled_dot_product_attention(query, key, v.half()).to(q.dtype)
    return result.transpose(1, 2) if tensor_layout == "NHD" else result
