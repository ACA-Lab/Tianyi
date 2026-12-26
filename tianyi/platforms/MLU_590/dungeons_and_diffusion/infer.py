"""Generate fantasy illustrations with Dungeons-and-Diffusion on MLU590."""

from pathlib import Path
from types import MethodType

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import draw_fp16_latents
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sd_fp16 import convolution

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/dungeons_and_diffusion/config.json"
)


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.dungeons_and_diffusion import infer

    pipe = infer.load_pipeline(config, device="mlu:0")
    # A100 rounds the convolution to FP16 before adding the channel bias.
    for component in (pipe.unet, pipe.vae):
        for layer in component.modules():
            if isinstance(layer, torch.nn.Conv2d) and layer.bias is not None:
                layer.forward = MethodType(convolution, layer)
    return pipe


def generate(pipe, prompt, *, seed, **sampling):
    scale = pipe.vae_scale_factor
    shape = (
        1,
        pipe.unet.config.in_channels,
        sampling["height"] // scale,
        sampling["width"] // scale,
    )
    generator = torch.Generator(device="mlu:0").manual_seed(seed)
    latents = draw_fp16_latents(
        shape, generator=generator, device="mlu:0", dtype=pipe.unet.dtype
    )
    with torch.inference_mode():
        return pipe(
            prompt=prompt, generator=generator, latents=latents, **sampling
        ).images[0]


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)
