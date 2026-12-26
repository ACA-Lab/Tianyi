"""Sample LSUN bedrooms with Sony's one-step CTM on MLU590."""

import math

import torch

from tianyi.models.ctm_lsun_bedroom.infer import main
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


def initial_noise(shape, seed, device):
    values, _ = normal_noise(seed, math.prod(shape))
    return torch.from_numpy(values).view(shape).to(device)


if __name__ == "__main__":
    set_precision()
    main(device="mlu:0", initial_noise=initial_noise)
