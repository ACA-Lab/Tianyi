"""Generate an 81-frame clip with CausVid."""

import numpy as np
import torch
from _imm_normal import radius

from tianyi.models.causvid import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


def normal_pair(x, y):
    turn = np.float32(2 * np.pi * 2**-32)
    angle = ((y.astype(np.float32).astype(np.float64) + 0.5) * float(turn)).astype(
        np.float32
    )
    r = radius(x)
    return r * np.sin(angle), r * np.cos(angle)


def prepare_noise(pipeline, shape, seed, device):
    # The initial video and the two draws per block share one Philox stream.
    noise = PhiloxNoise(seed, pair=normal_pair)
    pipeline.noise_like = noise.like
    return noise(shape, device=device, dtype=torch.bfloat16)


if __name__ == "__main__":
    use_fp32()
    infer.main("npu:0", prepare_noise=prepare_noise)
