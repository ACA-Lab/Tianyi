"""Sample depth-conditioned SDXL images with the A100 Euler noise sequence."""

from functools import partial
from importlib import import_module
from unittest.mock import patch

import torch
from PIL import Image

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise


def initial_noise(randn, shape, *, generator, **kwargs):
    native = randn(shape, generator=generator, **kwargs)
    noise = normal_noise(generator.initial_seed(), 0, native.numel())
    return torch.from_numpy(noise).view(shape).to(native.dtype).to(native.device)


def generate(pipe, request, sampling):
    from tianyi.models.diffusers_img2img import sample_image

    pipeline = import_module(type(pipe).__module__)
    draw = partial(initial_noise, pipeline.randn_tensor)
    with (
        Image.open(request["image"]) as depth,
        patch.object(pipeline, "randn_tensor", draw),
    ):
        sample_image(
            pipe, request, sampling, depth.convert("RGB"), generator_device="mlu:0"
        )
