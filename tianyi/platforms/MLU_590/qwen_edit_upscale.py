"""Run Qwen Image Edit with the Upscale2K adapter on one MLU590."""

import sys

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.qwen_image_rope import cache_frequencies, install


def load_pipeline(config):
    from tianyi.models.qwen_edit_upscale import build_pipeline

    pipe = build_pipeline(config)
    for module in (pipe.vae, pipe.text_encoder, pipe.transformer):
        module.to("mlu:0")
    cache_frequencies(pipe.transformer.pos_embed)
    return pipe


@torch.inference_mode()
def run(config, description):
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    import peft.tuners.lora.model as lora
    from diffusers.models.transformers import transformer_qwenimage

    from tianyi.models.qwen_edit_lora import edit_rgb

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    torch.set_num_threads(8)
    set_precision()
    install(transformer_qwenimage)
    run_cli(load_pipeline, edit_rgb, config, description)
