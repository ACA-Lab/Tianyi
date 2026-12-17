"""Generate 64 × 64 RGBA skins with DDIM on MLU590."""

import math

import torch

from tianyi.models.mineskin_diffusion.infer import main
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


def initial_noise(seed, shape, device):
    values = normal_noise(seed, 0, math.prod(shape))
    return torch.from_numpy(values.reshape(shape)).to(device)


if __name__ == "__main__":
    set_precision()
    main(device="mlu:0", initial_noise=initial_noise)
