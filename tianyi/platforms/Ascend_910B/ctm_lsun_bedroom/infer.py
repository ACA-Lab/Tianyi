"""Sample LSUN bedrooms with Sony's one-step CTM on Ascend 910B."""

import math

import torch
from _imm_normal import normal

from tianyi.models.ctm_lsun_bedroom.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import philox_pair


def initial_noise(shape, seed, device):
    values = normal(*philox_pair(seed, math.prod(shape)))
    return torch.from_numpy(values).view(shape).to(device)


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", initial_noise=initial_noise)
