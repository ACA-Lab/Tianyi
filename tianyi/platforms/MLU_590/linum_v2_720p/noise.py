"""Draw Linum's first BF16 latent for each seed in the batch."""

import math

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def initial_latents(seeds, size, device):
    samples = []
    for seed in seeds:
        values, _ = normal_noise(int(seed) % (1 << 32), math.prod(size))
        # The CUDA normal draw adds a zero mean, including for signed zero.
        values += 0.0
        samples.append(torch.from_numpy(values).reshape(size).bfloat16())
    return torch.stack(samples).to(device)
