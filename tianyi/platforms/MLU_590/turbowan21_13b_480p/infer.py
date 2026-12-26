"""Generate a 33-frame clip with TurboWan 2.1 1.3B on MLU590."""

import math
from pathlib import Path

import torch

from tianyi.models.turbowan import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise

CONFIG = Path(__file__).resolve().parents[3] / "models/turbowan21_13b_480p/config.json"
SOURCE = Path("/opt/tianyi/turbodiffusion/wan13/turbodiffusion/inference")


def noise_stream(seed, shape, device):
    count = math.prod(shape)
    # Each A100 thread draws four values per Philox counter.
    stride = math.ceil(count / (108 * 2048 * 4))
    counter = 0
    while True:
        values = normal_noise(seed, counter, count)
        yield torch.from_numpy(values).reshape(shape).to(device)
        counter += stride


if __name__ == "__main__":
    run_cli(CONFIG, __doc__, source=SOURCE)
