"""Generate images with IterComp on MLU590."""

import struct
import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/itercomp/config.json"


def group_norm(module, native_forward, value):
    if value.dtype != torch.float16 or value.ndim not in (3, 4):
        return native_forward(value)
    if value.ndim == 3:
        return group_norm(module, native_forward, value.unsqueeze(-1)).squeeze(-1)

    batch, channels, _, _ = value.shape
    groups = module.num_groups
    grouped = value.float().reshape(batch, groups, -1)
    eps = struct.unpack("e", struct.pack("e", module.eps))[0]
    variance, mean = torch.var_mean(grouped, dim=-1, correction=0, keepdim=True)
    # CUDA 2.6 stores the statistics in FP16 and computes the affine transform in FP32.
    mean = mean.half().float()
    inv_std = torch.rsqrt(variance + eps).half().float()
    if module.weight is None and module.bias is None:
        return ((grouped - mean) * inv_std).reshape_as(value).half()

    channels_per_group = channels // groups
    mean = mean.expand(batch, groups, channels_per_group).reshape(batch, channels, 1, 1)
    scale = inv_std.expand(batch, groups, channels_per_group).reshape(
        batch, channels, 1, 1
    )
    if module.weight is not None:
        scale = scale * module.weight.float().reshape(1, channels, 1, 1)
    bias = (
        torch.zeros_like(scale)
        if module.bias is None
        else module.bias.float().reshape(1, channels, 1, 1)
    )
    offset = torch.addcmul(bias, -scale, mean)
    return torch.addcmul(offset, value.float(), scale).half()


def load_pipeline(config):
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    pipe = load_sdxl(
        {
            **config,
            "cpu_threads": 8,
            "load_options": {**config["load_options"], "add_watermarker": False},
        },
        device="mlu:0",
    )
    for component in (pipe.unet, pipe.vae):
        for module in component.modules():
            if isinstance(module, torch.nn.GroupNorm):
                module.forward = partial(group_norm, module, module.forward)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
