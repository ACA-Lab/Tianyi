"""Animate a portrait with Live-Avatar on four MLU590 cards."""

import math

from tianyi.models.live_avatar.infer import main
from tianyi.platforms.MLU_590.a100_noise import normal_noise


def draw_noise(seed, shape, device):
    import torch

    noise, _ = normal_noise(seed, math.prod(shape))
    return torch.from_numpy(noise).view(shape).bfloat16().to(device)


if __name__ == "__main__":
    main()
