"""Generate illustrations with the Children's Drawings LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import scaled_dot_product_attention

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/z_image_turbo_childrens_drawings/config.json"
)


def attention(query, key, value, attn_mask=None, *args, **kwargs):
    if query.dtype != torch.bfloat16:
        return scaled_dot_product_attention(
            query, key, value, attn_mask, *args, **kwargs
        )
    if attn_mask is not None and attn_mask.dtype == query.dtype:
        attn_mask = attn_mask.float()
    output = scaled_dot_product_attention(
        query.float(), key.float(), value.float(), attn_mask, *args, **kwargs
    )
    return output.to(query.dtype)


if __name__ == "__main__":
    prepare_runtime()
    sys.modules["flash_attn"] = sys.modules["triton"] = None
    from tianyi.platforms.MLU_590.z_image_lora import load_pipeline
    from tianyi.platforms.MLU_590.z_image_rope import install_complex_cpu

    load = partial(
        load_pipeline,
        adapter_name="pixel_art",
        low_cpu_mem_usage=True,
        rotary=install_complex_cpu,
        threads=4,
    )
    with patch("torch.nn.functional.scaled_dot_product_attention", attention):
        run_cli(load, CONFIG, __doc__)
