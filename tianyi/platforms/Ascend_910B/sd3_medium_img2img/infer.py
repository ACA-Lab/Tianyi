"""Edit a 1024 × 1024 image with Stable Diffusion 3 Medium on Ascend."""

from functools import partial
from itertools import count
from pathlib import Path

import torch

from tianyi.models.diffusers_img2img import edit_resized, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise
from tianyi.platforms.Ascend_910B.sd15_edit import sampling_noise


def edit(pipe, request, sampling):
    # The VAE posterior and initial noise share a Philox stream for each image.
    offsets = count()

    def draw(shape, **kwargs):
        return sfu_noise(shape, counter=next(offsets), **kwargs)

    with sampling_noise(pipe, draw):
        edit_resized(pipe, request, sampling, size=(1024, 1024), generator_device="cpu")


if __name__ == "__main__":
    use_fp32()
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    config = (
        Path(__file__).resolve().parents[3] / "models/sd3_medium_img2img/config.json"
    )
    run_cli(partial(load_pipeline, device="npu:0"), edit, config, __doc__)
