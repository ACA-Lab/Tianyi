"""Generate images with Playground v2 1024px Aesthetic on MLU590."""

import sys
from functools import partial
from pathlib import Path
from struct import pack, unpack

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def group_norm(module, original, eps, value):
    if value.ndim != 4 or value.dtype != torch.float16:
        return original(value)

    batch, channels, _, _ = value.shape
    groups = module.num_groups
    grouped = value.float().reshape(batch, groups, -1)
    variance, mean = torch.var_mean(grouped, dim=-1, correction=0, keepdim=True)

    # PyTorch 2.6 CUDA stores the group mean and reciprocal standard deviation in FP16.
    mean = mean.half().float()
    inv_std = torch.rsqrt(variance + eps).half().float()
    mean = mean.expand(batch, groups, channels // groups).reshape(batch, channels, 1, 1)
    inv_std = inv_std.expand(batch, groups, channels // groups).reshape(
        batch, channels, 1, 1
    )
    scale = inv_std * module.weight.float().reshape(1, channels, 1, 1)
    bias = module.bias.float().reshape(1, channels, 1, 1)
    offset = torch.addcmul(bias, -scale, mean)
    return torch.addcmul(offset, value.float(), scale).half()


def load_pipeline(config):
    from diffusers import EulerAncestralDiscreteScheduler

    from tianyi.platforms.MLU_590.stable_diffusion_xl import load_pipeline as load_sdxl

    pipe = load_sdxl(config, scheduler=EulerAncestralDiscreteScheduler, upcast_vae=True)
    for module in pipe.unet.modules():
        if isinstance(module, torch.nn.GroupNorm):
            eps = unpack("e", pack("e", module.eps))[0]
            module.forward = partial(group_norm, module, module.forward, eps)
    return pipe


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    set_precision()
    torch.set_num_threads(8)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/playground_v2_1024px_aesthetic/config.json"
    )
    run_cli(load_pipeline, config, __doc__)


if __name__ == "__main__":
    main()
