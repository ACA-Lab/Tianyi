"""Load the tiled LTX decoder and match the A100 Euler ancestral sampler."""

from functools import wraps

import comfy.model_management as management
import torch
from comfy.k_diffusion import sampling
from comfy.model_base import LTXAV
from torch.nn import functional as F

from tianyi.platforms.MLU_590.a100_noise import normal_noise

from .tiled_vae_decode import LTXVTiledVAEDecode

NODE_CLASS_MAPPINGS = {"LTXVTiledVAEDecode": LTXVTiledVAEDecode}

# ComfyUI takes a byte delta on each load. The negative second request
# evicts layers before the next low-VRAM LoRA update.
LOAD_DELTAS = (
    34540282184,
    -50336891,
    5192909,
    5192417,
    5191926,
    5191434,
    5190943,
    5190451,
    5189960,
    5189468,
    5188977,
    5188485,
    5187994,
    5197988,
    5197496,
)


def install_weight_budget(reserve=0):
    load = management.LoadedModel.model_load
    # Claymation needs an extra 2 MiB after the initial load and eviction.
    budgets = iter(
        delta - reserve if i >= 2 else delta for i, delta in enumerate(LOAD_DELTAS)
    )

    @wraps(load)
    def load_model(self, lowvram_model_memory=0, force_patch_weights=False):
        if isinstance(self.model.model, LTXAV):
            lowvram_model_memory = next(budgets, lowvram_model_memory)
        return load(self, lowvram_model_memory, force_patch_weights)

    management.LoadedModel.model_load = load_model


def install_sampler():
    sample = sampling.sample_euler_ancestral_cfg_pp
    make_noise = sampling.default_noise_sampler

    def ancestral(x, seed):
        native = make_noise(x, seed=seed)
        offset = 0

        def draw(sigma, sigma_next):
            nonlocal offset
            native(sigma, sigma_next)
            noise, offset = normal_noise(seed, x.numel(), offset)
            return torch.from_numpy(noise).reshape_as(x).to(x.device)

        return draw

    @wraps(sample)
    def sample_euler(model, x, sigmas, *, extra_args, **kwargs):
        noise = ancestral(x, extra_args["seed"])
        return sample(
            model, x, sigmas, extra_args=extra_args, noise_sampler=noise, **kwargs
        )

    sampling.sample_euler_ancestral_cfg_pp = sample_euler


def install_bf16_rms_norm():
    original = F.rms_norm

    @wraps(original)
    def rms_norm(input, normalized_shape, weight=None, eps=None):
        if (
            input.device.type == "mlu"
            and input.dtype == torch.bfloat16
            and weight is not None
            and weight.dtype == input.dtype
            and eps == 1e-5
            and tuple(normalized_shape) == (input.shape[-1],)
        ):
            # PyTorch 2.6 rounds Q and K to BF16 before applying the weight.
            x = input.float()
            inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
            return (x * inv).to(input.dtype) * weight
        return original(input, normalized_shape, weight, eps)

    F.rms_norm = rms_norm
