"""Single-head VAE encoder mid-block attention with bounded query tiles."""

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

SHAPE = (8, 1024, 512)
QUERY_TILE = 128
SCALE = SHAPE[-1] ** -0.5
MARKER = "_vae_encoder_mid"


def math_attention(q, k, v, *, query_tile=QUERY_TILE):
    """Only tile queries. Every tile uses the complete K and V sequences."""
    dtype, device_type = q.dtype, q.device.type
    # Share the FP32 K/V conversion so the gradients of all query tiles sum in
    # accumulator precision before the single cast back to the input dtype.
    with (
        torch.autocast(device_type=device_type, enabled=False),
        sdpa_kernel(SDPBackend.MATH),
    ):
        q, k, v = (t.float().unsqueeze(1) for t in (q, k, v))
        output = [
            F.scaled_dot_product_attention(
                part, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=SCALE
            )
            for part in q.split(query_tile, dim=2)
        ]
        return torch.cat(output, dim=2).squeeze(1).to(dtype).contiguous()


def dispatch(original, block, q, k, v, *, device_type="mlu"):
    """Only the exact marked training site on the requested device may switch."""
    op = block.attention_op
    if (
        not getattr(block, MARKER, False)
        or not block.training
        or not torch.is_grad_enabled()
        or q.device.type != device_type
        or q.ndim != 3
        or q.shape[-1] != SHAPE[-1]
        or not any(t.requires_grad for t in (q, k, v))
    ):
        return original(q, k, v, attn_bias=None, op=op)

    if op is not None or any(
        t.shape != SHAPE
        or t.dtype != torch.float16
        or t.device != q.device
        or not t.is_contiguous()
        or not t.requires_grad
        for t in (q, k, v)
    ):
        raise ValueError(
            "unexpected VAE mid-block training Q/K/V, dtype, layout, gradients or attention override"
        )
    return math_attention(q, k, v)
