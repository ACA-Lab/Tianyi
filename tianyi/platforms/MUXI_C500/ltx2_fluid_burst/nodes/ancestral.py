"""Use A100 FP32 rounding for the Euler ancestral CFG++ noise draws."""

import torch
from comfy.k_diffusion import sampling

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal

NODE_CLASS_MAPPINGS = {}


def ancestral_noise(x, seed):
    generator = torch.Generator(device=x.device).manual_seed(seed)

    def draw(sigma, sigma_next):
        # Advance the native stream and replace only the sampled values.
        offset = generator.get_offset()
        noise = torch.randn(
            x.shape, dtype=x.dtype, device=x.device, generator=generator
        )
        values = normal(seed, x.numel(), start_offset=offset)
        return noise.copy_(torch.from_numpy(values).view_as(noise))

    return draw


sampling.default_noise_sampler = ancestral_noise
