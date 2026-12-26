"""Generate an image from Canny edges with XLabs FLUX ControlNet v2 on MLU590."""

import math
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.xlabs_controlnet import generate


def get_noise(num_samples, height, width, device, dtype, seed):
    shape = (num_samples, 16, 2 * math.ceil(height / 16), 2 * math.ceil(width / 16))
    noise, _ = normal_noise(seed, math.prod(shape))
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)


def project(layer, x):
    # Each T5 attention or feed-forward output rounds three partial sums to BF16.
    width = {4096: 1408, 10240: 3456}[layer.in_features]
    total = None
    for inputs, weight in zip(
        x.split(width, -1), layer.weight.split(width, -1), strict=True
    ):
        part = F.linear(inputs.float(), weight.float())
        total = (part if total is None else total.float() + part).bfloat16()
    return total


def load(config):
    from tianyi.models.xlabs_controlnet.model import load_pipeline

    pipe = load_pipeline(config, device="mlu:0")
    for layer in pipe.t5.encoder.modules():
        if isinstance(layer, torch.nn.Linear) and layer.out_features == 4096:
            layer.forward = partial(project, layer)
    return pipe


def main():
    prepare_runtime()
    import cv2

    cv2.setNumThreads(1)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/xlabs_flux_controlnet_canny_v2/config.json"
    )
    run_cli(load, partial(generate, noise=get_noise), config, __doc__)


if __name__ == "__main__":
    main()
