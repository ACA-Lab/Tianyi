"""Set up the XLabs FLUX IP-Adapter sampler on MLU590."""

import math
from functools import partial

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def get_noise(num_samples, height, width, device, dtype, seed):
    shape = (num_samples, 16, 2 * math.ceil(height / 16), 2 * math.ceil(width / 16))
    noise, _ = normal_noise(seed, math.prod(shape))
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)


def load_pipeline(config):
    from tianyi.models import xlabs_ip_adapter

    pipe = xlabs_ip_adapter.load_pipeline(config, device="mlu:0")
    from src.flux import xflux_pipeline
    from src.flux.modules import layers

    # Both IP-Adapters compute rotary embeddings on the MLU.
    layers.rope = partial(layers.rope, on_cpu=False)
    xflux_pipeline.get_noise = get_noise
    return pipe
