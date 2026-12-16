"""Run the Sulphur graph's SageAttention auto mode on MACA SDPA."""

import torch
import torch.nn.functional as F


def _restore_int8(x, block, lanes, pair):
    batch, heads, length, width = x.shape
    padded = F.pad(x, (0, 0, 0, -length % block))
    # Keep the SM80 kernel's per-thread Q and K groups when computing scales.
    groups = padded.float().reshape(batch, heads, -1, block // 8, lanes, width * pair)
    scale = groups.abs().amax(dim=(3, 5), keepdim=True) / 127 + 1e-7
    scaled = groups / scale
    quantized = (scaled + torch.where(scaled >= 0, 0.5, -0.5)).to(torch.int8)
    restored = (quantized.float() * scale).reshape(batch, heads, -1, width)
    return restored[:, :, :length].half()


def sageattn(q, k, v, tensor_layout="HND", is_causal=False, attn_mask=None):
    if tensor_layout == "NHD":
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))

    # SageAttention 2.2 auto mode on SM80 omits the mask supplied by KJNodes.
    query = _restore_int8(q, 32, 8, 1)
    key = _restore_int8(k - k.mean(2, keepdim=True), 64, 4, 2)
    out = F.scaled_dot_product_attention(query, key, v.half(), is_causal=is_causal)
    out = out.to(q.dtype)
    return out.transpose(1, 2) if tensor_layout == "NHD" else out
