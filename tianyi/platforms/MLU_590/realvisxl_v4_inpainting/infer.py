"""Edit an image with RealVisXL V4.0 Inpainting on MLU590."""

from functools import partial
from math import prod
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def edit(pipe, request, sampling):
    from diffusers.models.autoencoders import vae
    from diffusers.pipelines.stable_diffusion_xl import (
        pipeline_stable_diffusion_xl_inpaint,
    )

    from tianyi.models.full_frame_inpainting import edit_full_frame

    # Both VAE samples and the diffusion noise between them share one generator.
    offset = 0

    def draw(shape, *, generator, device, dtype, **kwargs):
        nonlocal offset
        noise, offset = normal_noise(generator.initial_seed(), prod(shape), offset)
        return torch.from_numpy(noise).reshape(shape).to(dtype=dtype).to(device)

    with (
        patch.object(vae, "randn_tensor", draw),
        patch.object(pipeline_stable_diffusion_xl_inpaint, "randn_tensor", draw),
    ):
        edit_full_frame(pipe, request, sampling, size=768, generator_device="mlu:0")


if __name__ == "__main__":
    prepare_runtime()
    torch.set_num_threads(4)
    from tianyi.models.realvisxl_v4_inpainting.infer import load_pipeline

    run_cli(
        partial(load_pipeline, device="mlu:0"),
        edit,
        Path(__file__).resolve().parents[3]
        / "models/realvisxl_v4_inpainting/config.json",
        __doc__,
    )
