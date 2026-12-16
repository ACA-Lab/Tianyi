"""Run DreamShaper 8 inpainting with a full-frame mask on MLU590."""

from functools import partial
from math import prod
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def draw(offset, shape, *, generator, device, dtype):
    noise, _ = normal_noise(generator.initial_seed(), prod(shape), offset)
    return torch.from_numpy(noise).reshape(shape).to(dtype=dtype).to(device)


def edit(pipe, request, sampling):
    from diffusers.models.autoencoders import vae
    from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion_inpaint

    from tianyi.models.full_frame_inpainting import edit_full_frame

    # At strength 1, the initial noise consumes four Philox words per thread
    # before the VAE samples the masked image.
    with (
        patch.object(
            pipeline_stable_diffusion_inpaint, "randn_tensor", partial(draw, 0)
        ),
        patch.object(vae, "randn_tensor", partial(draw, 4)),
    ):
        edit_full_frame(pipe, request, sampling, size=512, generator_device="mlu:0")


if __name__ == "__main__":
    prepare_runtime()
    torch.set_num_threads(4)
    from tianyi.models.dreamshaper_8_inpainting.infer import load_pipeline

    config = (
        Path(__file__).resolve().parents[3]
        / "models/dreamshaper_8_inpainting/config.json"
    )
    run_cli(partial(load_pipeline, device="mlu:0"), edit, config, __doc__)
