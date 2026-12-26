"""Generate yarn art with the SDXL Yarn Art Style LoRA on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models import diffusion_lora
from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MUXI_C500.studio_ghibli_redmond_v2.infer import (
    convolution,
    group_norm,
)


def project(layer, x):
    # Round each CLIP projection to FP16 before adding the bias.
    return F.linear(x, layer.weight) + layer.bias


def load_pipeline(config):
    pipe = diffusion_lora.load_pipeline(config)
    for encoder in (pipe.text_encoder, pipe.text_encoder_2):
        for layer in encoder.modules():
            if type(layer) is torch.nn.Linear and layer.bias is not None:
                layer.forward = partial(project, layer)
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            eps = torch.tensor(layer.eps, dtype=torch.float16).item()
            layer.forward = partial(group_norm, layer, eps)
        elif isinstance(layer, torch.nn.Conv2d) and layer.bias is not None:
            layer.forward = partial(convolution, layer)
    return pipe


def generate(pipe, prompt, *, prompt_suffix, **sampling):
    return generate_image(pipe, prompt + prompt_suffix, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
