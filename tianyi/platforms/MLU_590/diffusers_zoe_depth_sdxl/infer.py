"""Generate an SDXL image from a ZoeDepth map and caption on MLU590."""

from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sdxl_controlnet import (
    generate_from_map as sample,
)
from tianyi.platforms.MLU_590.sdxl_controlnet import (
    load_dpm_pipeline,
)

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/diffusers_zoe_depth_sdxl/config.json"
)


def generate_from_map(pipe, request, sampling):
    height, width = sampling["height"] // 8, sampling["width"] // 8
    noise, _ = normal_noise(request["seed"], 4 * height * width)
    latents = torch.from_numpy(noise.astype("float16")).reshape(1, 4, height, width)
    sample(pipe, request, {**sampling, "latents": latents.to("mlu:0")})


if __name__ == "__main__":
    run_cli(load_dpm_pipeline, generate_from_map, CONFIG, __doc__)
