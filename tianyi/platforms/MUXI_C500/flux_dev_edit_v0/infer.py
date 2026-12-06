"""Run FLUX.1-dev Edit v0 on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch.nn import functional as F

from tianyi.models.flux_dev_edit_v0 import infer
from tianyi.models.image_to_image import run_cli

CONFIG = Path(infer.__file__).with_name("config.json")
ATTENTION_BLOCK_ELEMENTS = 16_777_216
attention = F.scaled_dot_product_attention


def chunked_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    if (
        query.size(-2) * key.size(-2) <= ATTENTION_BLOCK_ELEMENTS
        or attn_mask is not None
        or dropout_p
        or is_causal
    ):
        return attention(query, key, value, attn_mask, dropout_p, is_causal, **kwargs)

    size = max(128, min(2048, ATTENTION_BLOCK_ELEMENTS // key.size(-2)))
    return torch.cat(
        [attention(block, key, value, **kwargs) for block in query.split(size, dim=-2)],
        dim=-2,
    )


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        large_image = source.width * source.height > 1920 * 1080

    if large_image:
        # Split queries for large images while retaining every key and value.
        with patch.object(F, "scaled_dot_product_attention", chunked_attention):
            return infer.edit(pipe, request, sampling)
    return infer.edit(pipe, request, sampling)


if __name__ == "__main__":
    run_cli(infer.load_pipeline, edit, CONFIG, __doc__)
