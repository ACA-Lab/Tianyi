"""Guide FLUX.1-dev with Canny edges from a reference image on MLU590."""

import math

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.xlabs_controlnet import run


def get_noise(num_samples, height, width, device, dtype, seed):
    shape = (num_samples, 16, 2 * math.ceil(height / 16), 2 * math.ceil(width / 16))
    noise, _ = normal_noise(seed, math.prod(shape))
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)


if __name__ == "__main__":
    run("xlabs_flux_controlnet_canny", __doc__, noise=get_noise)
