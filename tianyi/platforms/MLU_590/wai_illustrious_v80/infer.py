"""Generate images with WAI Illustrious v8.0 on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/wai_illustrious_v80/config.json"


def clip_linear(module, value):
    bias = None if module.bias is None else module.bias.float()
    return F.linear(value.float(), module.weight.float(), bias).to(value.dtype)


def clip_norm(module, value):
    weight = None if module.weight is None else module.weight.float()
    bias = None if module.bias is None else module.bias.float()
    return F.layer_norm(
        value.float(), module.normalized_shape, weight, bias, module.eps
    ).to(value.dtype)


def group_norm(module, original, value):
    if (
        value.device.type != "mlu"
        or value.ndim != 4
        or value.dtype != torch.float16
        or module.weight is None
        or module.bias is None
        or module.weight.dtype != value.dtype
        or module.bias.dtype != value.dtype
    ):
        return original(value)

    batch, channels = value.shape[:2]
    groups = module.num_groups
    grouped = value.float().reshape(batch, groups, -1)
    mean = grouped.mean(dim=-1)
    variance = ((grouped - mean.unsqueeze(-1)) ** 2).mean(dim=-1)
    eps = torch.tensor(module.eps, dtype=torch.float16, device=value.device).float()
    mean = mean.half().float().repeat_interleave(channels // groups)
    inv_std = torch.rsqrt(variance + eps).half().float()
    inv_std = inv_std.repeat_interleave(channels // groups)
    scale = inv_std.reshape(batch, channels, 1, 1) * module.weight.float().reshape(
        1, channels, 1, 1
    )
    bias = module.bias.float().reshape(1, channels, 1, 1)
    bias = bias - scale * mean.reshape(batch, channels, 1, 1)
    return (value.float() * scale + bias).to(value.dtype)


def load_pipeline(config):
    from tianyi.platforms.MLU_590.stable_diffusion_xl import load_pipeline as load_sdxl

    torch.set_num_threads(4)
    set_precision()
    pipe = load_sdxl(config, scheduler=None, upcast_vae=False)
    for module in pipe.text_encoder.modules():
        if isinstance(module, torch.nn.Linear):
            module.forward = partial(clip_linear, module)
        elif isinstance(module, torch.nn.LayerNorm):
            module.forward = partial(clip_norm, module)
    for module in pipe.unet.modules():
        if isinstance(module, torch.nn.GroupNorm):
            module.forward = partial(group_norm, module, module.forward)
    return pipe


if __name__ == "__main__":
    for optional_module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[optional_module] = None
    run_cli(load_pipeline, CONFIG, __doc__)
