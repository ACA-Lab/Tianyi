"""Generate pixel art with the Pixel Art XL LoRA on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.diffusion_lora import load_pipeline as load_lora
from tianyi.models.pixel_art_xl import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.pattern_diffusion.infer import clip_layer_norm
from tianyi.platforms.MUXI_C500.proteus_v0_1.infer import ScheduleAlphas
from tianyi.platforms.MUXI_C500.xinsir_scribble_sdxl.infer import group_norm


def load_pipeline(config):
    pipe = load_lora(config)
    scheduler = pipe.scheduler
    scheduler.alphas_cumprod = scheduler.alphas_cumprod.as_subclass(ScheduleAlphas)
    for layer in pipe.text_encoder.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(clip_layer_norm, layer)
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
