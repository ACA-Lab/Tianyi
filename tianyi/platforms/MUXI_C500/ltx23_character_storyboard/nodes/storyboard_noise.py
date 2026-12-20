"""Match A100 rounding for the seven Euler ancestral draws."""

from comfy.k_diffusion import sampling

from tianyi.platforms.MUXI_C500.ltx2_fluid_burst.nodes.ancestral import (
    ancestral_noise,
)

NODE_CLASS_MAPPINGS = {}


def storyboard_noise(x, seed):
    sample = ancestral_noise(x, seed)

    def draw(sigma, sigma_next):
        # CUDA rounds zero samples to +0.0.
        noise = sample(sigma, sigma_next)
        return noise.masked_fill_(noise == 0, 0.0)

    return draw


sampling.default_noise_sampler = storyboard_noise
