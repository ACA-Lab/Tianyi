"""Generate top-down textures with SDXL on MLU590."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_layer_norm
from tianyi.platforms.MLU_590.sd15_diffusers import (
    generate_with_a100_latents,
    prepare_runtime,
)
from tianyi.platforms.MLU_590.sdxl_base_lora import apply_fp16_unet

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/texture_synthesis_sdxl_lora/config.json"
)


def load_pipeline(config):
    sys.modules.update(apex=None, bitsandbytes=None)
    prepare_runtime()
    from tianyi.models.sdxl_lora import load_pipeline as load_sdxl

    pipe = load_sdxl(config, device="mlu:0")
    use_fp16_layer_norm(pipe.unet, pipe.text_encoder, pipe.text_encoder_2)
    return apply_fp16_unet(pipe, native_norm=True)


def silu(input, inplace=False, *, original=F.silu):
    # Round the sigmoid before multiplication, leaving the FP32 decoder unchanged.
    if input.dtype != torch.float16:
        return original(input, inplace=inplace)
    output = input * input.sigmoid()
    return input.copy_(output) if inplace else output


if __name__ == "__main__":
    with patch.object(F, "silu", silu):
        run_cli(
            load_pipeline,
            CONFIG,
            __doc__,
            generate=generate_with_a100_latents,
            sampling_overrides={"generator_device": "mlu:0"},
        )
