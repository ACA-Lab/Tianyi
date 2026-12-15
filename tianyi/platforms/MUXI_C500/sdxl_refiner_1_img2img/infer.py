"""Refine high-resolution images with SDXL on MetaX C500."""

from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.functional import scaled_dot_product_attention as sdpa

from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_refiner_1_img2img import infer


def vae_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    if (
        query.size(-2) > 60000
        and query.size(-2) == key.size(-2)
        and key.size(-1) == 512
        and attn_mask is None
        and not dropout_p
        and not is_causal
    ):
        return torch.cat(
            [sdpa(block, key, value, **kwargs) for block in query.split(2048, dim=-2)],
            dim=-2,
        )
    return sdpa(query, key, value, attn_mask, dropout_p, is_causal, **kwargs)


if __name__ == "__main__":
    F.scaled_dot_product_attention = vae_attention
    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
