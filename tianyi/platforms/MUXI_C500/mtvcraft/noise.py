"""Draw the MTVCraft SDE sampler noise in A100 element order."""

import torch

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def sampler_noise(x):
    generator = torch.cuda.default_generators[x.device.index]
    offset = generator.get_offset()
    # Keep intervening draws, including the VAE posterior, on the native stream.
    torch.randn_like(x)
    values = normal(generator.initial_seed(), x.numel(), start_offset=offset)
    return torch.from_numpy(values).view_as(x).to(x.device)
