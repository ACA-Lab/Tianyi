from pathlib import Path

import torch

from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


def latent(seed, width):
    return torch.from_numpy(normal_block(seed, (1, width), 0)).to("npu:0")


def generate(name, run, **kwargs):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run(config, device="npu:0", draw=latent, **kwargs)
