"""Compute the Terra time embedding on C500."""

import math

import torch

from tianyi.models.terra_4m.torch_denoiser import Denoiser


class Terra(Denoiser):
    def __init__(self, params, config, device):
        super().__init__(params, config, device)
        frequencies = (
            torch.linspace(
                0,
                math.log(config["embedding_max_frequency"]),
                config["embedding_dim"] // 2,
                device=device,
            )
            .bfloat16()
            .exp()
        )
        self.speeds = 2.0 * math.pi * frequencies

    def __call__(self, image, time):
        # Flax resizes the time embedding to one channel by nearest neighbor.
        angles = self.speeds * time
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1).bfloat16()
        mid = embedding.shape[-1] // 2
        channel = embedding[..., mid : mid + 1].expand_as(image)
        x = torch.cat((image, channel), dim=-1).permute(0, 3, 1, 2)
        return self.denoise(x).permute(0, 2, 3, 1).contiguous()
