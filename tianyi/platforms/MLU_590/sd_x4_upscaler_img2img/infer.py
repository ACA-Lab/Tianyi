"""Upscale an image with Stable Diffusion x4 on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion_upscale

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd_x4_upscaler_img2img import infer
from tianyi.platforms.MLU_590.a100_noise import draw_fp16_latents
from tianyi.platforms.MLU_590.precision import set_precision


def upscale(pipe, request, sampling):
    # Low-resolution noise and initial latents use consecutive Philox offsets.
    with patch.object(
        pipeline_stable_diffusion_upscale, "randn_tensor", draw_fp16_latents
    ):
        infer.upscale(pipe, request, sampling, generator_device="mlu:0")


if __name__ == "__main__":
    set_precision()
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        upscale,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
