"""Generate an image from a reference and a prompt with XLabs IP-Adapter v2."""

import math
from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def get_noise(num_samples, height, width, device, dtype, seed):
    shape = (num_samples, 16, 2 * math.ceil(height / 16), 2 * math.ceil(width / 16))
    noise, _ = normal_noise(seed, math.prod(shape))
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)


def load_pipeline(config):
    from tianyi.models import xlabs_ip_adapter

    pipe = xlabs_ip_adapter.load_pipeline(config, device="mlu:0")
    from src.flux import xflux_pipeline
    from src.flux.modules import layers

    # IP-Adapter v2 builds the rotary table on device with MLU float conversion.
    layers.rope = partial(layers.rope, on_cpu=False)
    xflux_pipeline.get_noise = get_noise
    return pipe


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.xlabs_ip_adapter import generate

    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline,
        generate,
        models / "xlabs_flux_ip_adapter_v2/config.json",
        __doc__,
    )
