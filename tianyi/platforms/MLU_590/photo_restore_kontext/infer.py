"""Restore photographs with FLUX.1 Kontext on MLU590."""

from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import apply_lora
from tianyi.models.photo_restore_kontext.infer import edit
from tianyi.platforms.MLU_590.kontext_dev import load_native_base
from tianyi.platforms.MLU_590.precision import set_precision

native_attention = F.scaled_dot_product_attention


def load_pipeline(config):
    set_precision()
    pipe = load_native_base()
    pipe.enable_model_cpu_offload(gpu_id=0, device="mlu")
    apply_lora(pipe, config["lora"])
    return pipe, config["prompt_prefix"]


def attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    if query.size(-2) < 100_000 or attn_mask is not None or dropout_p or is_causal:
        return native_attention(
            query, key, value, attn_mask, dropout_p, is_causal, **kwargs
        )

    # The VAE encodes the full source photo, which can reach 129,600 tokens.
    key, value = key.contiguous(), value.contiguous()
    return torch.cat(
        [
            native_attention(rows.contiguous(), key, value, **kwargs)
            for rows in query.split(512, dim=-2)
        ],
        dim=-2,
    )


def restore(model, request, sampling):
    with patch.object(F, "scaled_dot_product_attention", attention):
        edit(model, request, sampling, generator_device="mlu:0")


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/photo_restore_kontext/config.json"
    )
    run_cli(load_pipeline, restore, config, __doc__)
