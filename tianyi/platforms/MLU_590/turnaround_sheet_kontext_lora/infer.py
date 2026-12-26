"""Generate a character turnaround sheet with Kontext on MLU590."""

import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/turnaround_sheet_kontext_lora/config.json"
)
VAE_SCORE_MEMORY = 1 << 30


def load_pipeline(config):
    import peft.tuners.lora.model as lora_model

    from tianyi.models.kontext_dev.model import apply_lora, load_base

    torch.set_num_threads(4)
    set_precision()
    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
    pipe = load_base()
    apply_lora(pipe, config["lora"])
    pipe.enable_model_cpu_offload(device="mlu:0")
    return pipe, config["prompt_prefix"]


def edit_turnaround(pipe, request, sampling):
    from tianyi.models.kontext_dev.model import edit

    attention = F.scaled_dot_product_attention

    def split_query(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        *,
        scale=None,
        enable_gqa=False,
    ):
        options = dict(
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        shape = (1, 1, 129600, 512)
        if (
            query.shape != shape
            or key.shape != shape
            or value.shape != shape
            or query.dtype != torch.bfloat16
            or attn_mask is not None
            or dropout_p
            or is_causal
            or enable_gqa
        ):
            return attention(query, key, value, **options)
        # Keep full K/V and bound each FP32 score workspace to 1 GiB.
        rows = min(1024, VAE_SCORE_MEMORY // (4 * key.shape[-2]))
        return torch.cat(
            [
                attention(section.contiguous(), key, value, **options)
                for section in query.split(rows, dim=-2)
            ],
            dim=-2,
        )

    F.scaled_dot_product_attention = split_query
    try:
        return edit(pipe, request, sampling, prepare_image=None, generator_device="cpu")
    finally:
        F.scaled_dot_product_attention = attention


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    run_cli(
        load_pipeline,
        edit_turnaround,
        CONFIG,
        __doc__,
    )
