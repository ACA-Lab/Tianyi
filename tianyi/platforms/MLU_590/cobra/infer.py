"""Colorize line art from three reference pages on MLU590."""

import math
import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise


def noise_stream(seed):
    offset = 0

    def draw(shape, *, generator=None, device, dtype, layout=None):
        nonlocal offset
        if dtype != torch.float16:
            raise ValueError("Cobra samples FP16 latents")
        values, offset = normal_noise(
            seed, math.prod(shape), offset, positive_radius=True
        )
        return torch.from_numpy(values.astype("float16")).view(shape).to(device)

    return draw


@torch.inference_mode()
def colorize(generate, request, sampling):
    from diffusers.models.autoencoders import vae
    from diffusers.pipelines.cobra import pipeline_cobra_pixart

    from tianyi.models.cobra import infer

    # The pipeline uses an explicit generator. The four VAE draws use the global one.
    pipeline_cobra_pixart.randn_tensor = noise_stream(request["seed"])
    vae.randn_tensor = noise_stream(request["seed"])
    infer.colorize(generate, request, sampling)


if __name__ == "__main__":
    from tianyi.platforms.MLU_590.precision import set_precision

    for backend in ("transformer_engine", "xformers", "deepspeed"):
        sys.modules[backend] = None
    set_precision()
    from tianyi.models.cobra import infer

    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        colorize,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        image_count=4,
        prompt_required=False,
    )
