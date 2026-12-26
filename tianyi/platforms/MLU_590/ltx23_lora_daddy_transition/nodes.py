"""Match the A100 LoRA layer placement and PyTorch 2.6 rounding."""

from functools import partial, wraps

import comfy.model_management as management
import torch
from comfy.model_base import LTXAV
from torch.nn import functional as F

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler

NODE_CLASS_MAPPINGS = {}

# ComfyUI applies resident and offloaded LoRA weights at different precisions.
# Keep the A100 byte limits for the first load and subsequent reloads.
first_load = iter([28_094_641_356.8])
load = management.LoadedModel.model_load
rms_norm = F.rms_norm


@wraps(load)
def load_model(self, lowvram_model_memory=0, force_patch_weights=False):
    if isinstance(self.model.model, LTXAV):
        lowvram_model_memory = next(first_load, 27_891_049_676.8)
    return load(self, lowvram_model_memory, force_patch_weights)


@wraps(rms_norm)
def rms_norm_26(input, normalized_shape, weight=None, eps=None):
    if input.device.type != "mlu" or input.dtype not in (torch.bfloat16, torch.float16):
        return rms_norm(input, normalized_shape, weight, eps)

    dims = tuple(range(-len(normalized_shape), 0))
    eps = torch.finfo(input.dtype).eps if eps is None else eps
    eps = torch.tensor(eps, dtype=input.dtype, device="cpu").item()
    x = input.float()
    inv = torch.rsqrt(x.square().mean(dims, keepdim=True) + eps)
    y = (x * inv).to(input.dtype)
    return y if weight is None else y * weight


management.LoadedModel.model_load = load_model
F.rms_norm = rms_norm_26
install_sampler(partial(normal_noise, positive_radius=True))
