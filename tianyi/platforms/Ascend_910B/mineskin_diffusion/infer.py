"""Sample RGBA skins on Ascend 910B."""

import torch

from tianyi.models.mineskin_diffusion.infer import main

from ..device import use_fp32
from ..noise import sfu_noise


def initial_noise(seed, shape, device):
    generator = torch.Generator().manual_seed(seed)
    return sfu_noise(shape, generator=generator, dtype=torch.float32, device=device)


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", initial_noise=initial_noise)
