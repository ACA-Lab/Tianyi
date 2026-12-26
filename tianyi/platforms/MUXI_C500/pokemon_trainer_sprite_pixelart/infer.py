"""Generate 768-pixel trainer sprites with an SDXL LoRA on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.diffusion_lora import load_pipeline as load_sdxl
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.scaled_linear import ScheduleAlphas


def project(layer, adapter, x):
    base = layer.base_layer(x)
    low = layer.lora_A[adapter](layer.lora_dropout[adapter](x))
    # The adapter uses unit scale, so addmm can add the projection directly.
    result = torch.addmm(
        base.reshape(-1, base.shape[-1]),
        low.reshape(-1, low.shape[-1]),
        layer.lora_B[adapter].weight.T,
    )
    return result.view_as(base)


def load_pipeline(config):
    pipe = load_sdxl(config)
    scheduler = pipe.scheduler
    scheduler.alphas_cumprod = scheduler.alphas_cumprod.as_subclass(ScheduleAlphas)
    for model in (pipe.unet, pipe.text_encoder, pipe.text_encoder_2):
        for layer in model.modules():
            if getattr(layer, "lora_A", None):
                (adapter,) = layer.active_adapters
                layer.forward = partial(project, layer, adapter)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
