"""Apply the Glass Prism Kontext LoRA on MLU590."""

from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit
from tianyi.platforms.MLU_590.kontext_dev import load_then_offload

native_attention = F.scaled_dot_product_attention


def chunked_attention(query, key, value):
    # Limit FP32 scores to 256 MiB per block. Each row sees all keys.
    batch, heads, _, width = query.shape
    rows = max(1, min(2048, (1 << 26) // (batch * heads * key.size(-2))))
    keys = key.float().transpose(-2, -1)
    values = value.float()
    blocks = []
    for part in query.split(rows, dim=-2):
        scores = (part.float() @ keys) * (width**-0.5)
        blocks.append((scores.softmax(-1) @ values).to(query.dtype))
    return torch.cat(blocks, dim=-2)


def attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **options
):
    args = query, key, value, attn_mask, dropout_p, is_causal
    score_bytes = query.numel() // query.size(-1) * key.size(-2) * 4
    if score_bytes <= 1 << 30:
        return native_attention(*args, **options)

    backends = torch.backends.mlu.matmul, torch.backends.mlu.custom, torch.backends.cnnl
    previous = [backend.allow_tf32 for backend in backends]
    try:
        for backend in backends:
            backend.allow_tf32 = False
        if (
            query.size(-2) <= 8192
            or attn_mask is not None
            or dropout_p
            or is_causal
            or options.get("enable_gqa")
            or options.get("scale") not in (None, query.size(-1) ** -0.5)
        ):
            return native_attention(*args, **options)
        return chunked_attention(query, key, value)
    finally:
        for backend, enabled in zip(backends, previous):
            backend.allow_tf32 = enabled


def edit_glass(model, request, sampling):
    with patch.object(F, "scaled_dot_product_attention", attention):
        edit(model, request, sampling, prepare_image=None, generator_device="cpu")


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/glass_prism_kontext_lora/config.json"
    )
    run_cli(load_then_offload, edit_glass, config, __doc__)
