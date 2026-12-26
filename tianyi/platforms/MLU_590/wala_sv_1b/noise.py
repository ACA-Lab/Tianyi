"""Match the A100 Philox counter for each WaLa diffusion draw."""

import torch

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise


def sample_noise(native, draw):
    # The 4 × 12³ latent consumes one Philox block per thread at each step.
    values = normal_noise(torch.initial_seed(), draw, native.numel(), round_words=True)
    return torch.from_numpy(values).reshape_as(native).to(native)
