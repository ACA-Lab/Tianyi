"""Draw initial diffusion noise with A100 rounding on C500."""

import torch
from diffusers.utils.torch_utils import randn_tensor

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def initial_noise(shape, generator, device, dtype):
    # Advance the C500 generator once, as in the original FLUX sampler.
    randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), torch.Size(shape).numel())
    return torch.from_numpy(values).reshape(shape).to(device=device, dtype=dtype)
