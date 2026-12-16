"""Run Stable Diffusion 1.5 full-frame inpainting on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def draw(randn, counter, *args, **kwargs):
    # Advance the MLU stream before replacing the sample with the Philox draw.
    native = randn(*args, **kwargs)
    seed = kwargs["generator"].initial_seed()
    values = normal_noise(seed, counter, native.numel(), round_words=True)
    return (
        torch.from_numpy(values.astype("float16")).reshape_as(native).to(native.device)
    )


def edit(pipe, request, sampling):
    from diffusers.models.autoencoders import vae
    from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion_inpaint

    from tianyi.models.full_frame_inpainting import edit_full_frame

    inpaint = pipeline_stable_diffusion_inpaint
    initial = partial(draw, inpaint.randn_tensor, 0)
    masked = partial(draw, vae.randn_tensor, 1)
    with (
        patch.object(inpaint, "randn_tensor", initial),
        patch.object(vae, "randn_tensor", masked),
    ):
        edit_full_frame(pipe, request, sampling, generator_device="mlu:0")


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.full_frame_inpainting import load_sd_inpaint_fp16

    config = Path(__file__).resolve().parents[3] / "models/sd15_inpainting/config.json"
    run_cli(partial(load_sd_inpaint_fp16, device="mlu:0"), edit, config, __doc__)
