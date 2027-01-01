"""Generate Stable Zero123 views on MLU590."""

import math

import torch

from tianyi.models.stable_zero123 import infer
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

DEFAULT_SEED = infer.DEFAULT_SEED
NOMINAL_DISTANCE = infer.NOMINAL_DISTANCE
generate_views = infer.generate_views


class ViewSampler:
    """Follow the A100 draw order across objects and camera views."""

    def __init__(self, sampler, seed):
        self.sampler = sampler
        self.seed = seed
        self.offset = 0

    def sample(self, *, batch_size, shape, **kwargs):
        size = (batch_size, *shape)
        noise, end = normal_noise(self.seed, math.prod(size), self.offset)
        device = self.sampler.model.betas.device
        initial = torch.from_numpy(noise).reshape(size).to(device)
        result = self.sampler.sample(
            batch_size=batch_size, shape=shape, x_T=initial, **kwargs
        )
        # DDIM draws the initial latent and one noise tensor per update, even
        # with eta=0. The upstream t_start=-1 skips the final schedule entry.
        draws = 1 + len(self.sampler.ddim_timesteps[:-1])
        self.offset += draws * (end - self.offset)
        return result


def load_model(seed):
    set_precision()
    model, sampler, sampling = infer.load_model(seed, device="mlu:0")
    return model, ViewSampler(sampler, seed), sampling


if __name__ == "__main__":
    infer.main(loader=load_model)
