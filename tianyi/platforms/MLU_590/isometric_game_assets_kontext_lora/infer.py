"""Turn a reference image into an isometric game asset with Kontext on MLU590."""

import sys
from functools import partial
from math import prod
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.kontext_dev import load_pipeline

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/isometric_game_assets_kontext_lora/config.json"
)


def initial_noise(shape, *, generator, device, dtype, layout=None):
    noise, _ = normal_noise(generator.initial_seed(), prod(shape))
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)


def edit_asset(model, request, sampling):
    from diffusers.pipelines.flux import pipeline_flux_kontext

    with patch.object(pipeline_flux_kontext, "randn_tensor", initial_noise):
        edit(model, request, sampling, generator_device="mlu:0")


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.kontext_dev.kohya import apply_kohya_lora

    run_cli(
        partial(load_pipeline, attach=apply_kohya_lora), edit_asset, CONFIG, __doc__
    )
