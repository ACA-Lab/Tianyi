"""Keep the LTXAV weight partition and Euler noise stream aligned with A100."""

from itertools import count

import torch
from comfy.k_diffusion import sampling
from comfy.model_patcher import ModelPatcher
from server import PromptServer

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal

NODE_CLASS_MAPPINGS = {}
# ComfyUI retains weights between the five DAVIS clips. The second load
# releases 32 MiB, then later loads use the remaining A100 budgets.
LIMITS_MIB = (32917.10, 32917.10, 32800.98, 32720.96, 32640.94)
clip_index = -1
load = ModelPatcher.partially_load
sampler = sampling.default_noise_sampler


def next_clip(request):
    global clip_index
    clip_index += 1
    return request


def load_ltxav(self, device_to, extra_memory=0, force_patch_weights=False):
    if type(self.model).__name__ == "LTXAV":
        loaded = self.loaded_size()
        if clip_index == 1 and loaded:
            extra_memory = min(extra_memory, -(32 * 1024**2))
        else:
            limit = round(LIMITS_MIB[clip_index] * 1024**2)
            extra_memory = min(extra_memory, max(0, limit - loaded))
    return load(self, device_to, extra_memory, force_patch_weights)


def ancestral_noise(x, seed):
    advance = sampler(x, seed=seed)
    offsets = count(0, 4)

    def draw(sigma, sigma_next):
        noise = advance(sigma, sigma_next)
        values = normal(seed, x.numel(), start_offset=next(offsets))
        return noise.copy_(torch.from_numpy(values).view_as(noise))

    return draw


PromptServer.instance.add_on_prompt_handler(next_clip)
ModelPatcher.partially_load = load_ltxav
sampling.default_noise_sampler = ancestral_noise
