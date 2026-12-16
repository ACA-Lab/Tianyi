import os
import random

import numpy as np
import torch

from tianyi.models.shaper.infer import main


def seed_inference():
    random.seed(613)
    np.random.seed(613)
    torch.manual_seed(613)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def initial_noise(shape, device):
    # Advance the native stream even when both platforms use the same first draw.
    noise = torch.randn(shape, device=device)
    if path := os.environ.get("SHAPER_NOISE"):
        noise = torch.load(path, map_location=device, weights_only=True)
    return noise


if __name__ == "__main__":
    main()
