"""Run Tune-A-Video on Ascend with the same PNDM schedule and initial latents."""

from pathlib import Path

import torch

from tianyi.models.tuneavideo_video import generate
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def initial_noise(pipe, sampling, generator):
    scale = pipe.vae_scale_factor
    shape = (
        1,
        pipe.unet.config.in_channels,
        sampling["video_length"],
        sampling["height"] // scale,
        sampling["width"] // scale,
    )
    return sfu_noise(
        shape, generator=generator, device=generator.device, dtype=torch.float16
    )


def run(model):
    use_fp32()
    config = Path(model.__file__).with_name("config.json")
    generate(config, device="npu:0", initial_noise=initial_noise)
