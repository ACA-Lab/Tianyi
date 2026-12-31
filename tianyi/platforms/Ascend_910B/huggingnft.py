"""Sample the original HuggingNFT generator with the A100 seed sequence."""

from pathlib import Path

import numpy as np
import torch

from tianyi.models.huggingnft_gan import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_noise, philox_pair


def latents(dimension, seeds):
    samples = [normal_noise(seed, dimension) for seed in seeds]
    return torch.from_numpy(np.stack(samples)).to("npu:0")


def sfu_latents(dimension, seeds):
    """Match the A100 sine and log rounding for the 256-element draws."""
    from _imm_normal import normal

    samples = [normal(*philox_pair(seed, dimension)) for seed in seeds]
    return torch.from_numpy(np.stack(samples)).to("npu:0")


def main(name, *, sample=latents):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(config, device="npu:0", sample=sample)
