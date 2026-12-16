"""Run the XLabs FLUX ControlNet sampler with BF16 Philox noise on MLU590."""

import math
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def get_noise(num_samples, height, width, device, dtype, seed):
    shape = (num_samples, 16, 2 * math.ceil(height / 16), 2 * math.ceil(width / 16))
    noise = normal_noise(seed, 0, math.prod(shape), round_words=True)
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)


def generate(pipe, request, sampling, *, noise):
    from src.flux import xflux_pipeline

    from tianyi.models.xlabs_controlnet.model import generate as sample

    with patch.object(xflux_pipeline, "get_noise", noise):
        sample(pipe, request, sampling)


def run(model, description, *, annotator=None, noise=get_noise):
    prepare_runtime()

    import cv2

    from tianyi.models.xlabs_controlnet.model import load_pipeline

    cv2.setNumThreads(1)
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    loader = partial(load_pipeline, annotator=annotator, device="mlu:0")
    run_cli(loader, partial(generate, noise=noise), config, description)
