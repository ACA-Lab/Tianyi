"""Generate 81 frames with TurboWan 2.1 14B 720P on MLU590."""

import math
from pathlib import Path

import torch

from tianyi.models.turbowan import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise


def noise_stream(seed, shape, device):
    count = math.prod(shape)
    offset = 0
    while True:
        values, offset = normal_noise(seed, count, offset)
        yield torch.from_numpy(values).reshape(shape).to(device)


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/turbowan21_14b_720p"
    source = Path("/opt/tianyi/turbodiffusion/wan720/turbodiffusion/inference")
    run_cli(model / "config.json", __doc__, source=source)
