"""Generate an image from a control map and caption with SDXL ControlNet."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_controlnet import generate_from_map, load_dpm_pipeline
from tianyi.platforms.Ascend_910B.controlnet import sample
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sdxl import use_exact_geglu


def load_pipeline(config):
    pipe = load_dpm_pipeline(config, device="npu:0")
    use_exact_geglu(pipe.unet)
    use_exact_geglu(pipe.controlnet)
    return pipe


def generate(pipe, request, sampling):
    shape = (1, 4, sampling["height"] // 8, sampling["width"] // 8)
    latents = Philox(request["seed"], 1).draw(
        shape, device="npu:0", dtype=torch.float16
    )
    generate_from_map(pipe, request, sampling, sample=partial(sample, latents=latents))


def main(name):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(load_pipeline, generate, config, __doc__)
