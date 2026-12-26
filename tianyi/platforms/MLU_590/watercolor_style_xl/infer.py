"""Generate watercolor illustrations with SDXL on MLU590."""

import sys
from functools import partial
from pathlib import Path
from struct import pack, unpack

import torch

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/watercolor_style_xl/config.json"


def group_norm(layer, native_forward, eps, inputs):
    if inputs.ndim != 4 or inputs.dtype != torch.float16:
        return native_forward(inputs)
    batch, channels, _, _ = inputs.shape
    groups = layer.num_groups
    values = inputs.float().reshape(batch, groups, -1)
    variance, mean = torch.var_mean(values, dim=-1, correction=0, keepdim=True)

    # The archived FP16 path rounds the group statistics before applying affine.
    mean = mean.half().float()
    inv_std = torch.rsqrt(variance + eps).half().float()
    mean = mean.repeat_interleave(channels // groups, 1).reshape(batch, channels, 1, 1)
    inv_std = inv_std.repeat_interleave(channels // groups, 1).reshape(
        batch, channels, 1, 1
    )
    scale = inv_std * layer.weight.float().reshape(1, channels, 1, 1)
    offset = layer.bias.float().reshape(1, channels, 1, 1) - scale * mean
    return (inputs.float() * scale + offset).half()


def load_mlu_pipeline(config):
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    from tianyi.models.stable_diffusion_xl import load_lora_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    pipe = load_lora_pipeline(config, device="mlu:0", upcast_vae=True)
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            eps = unpack("e", pack("e", layer.eps))[0]
            layer.forward = partial(group_norm, layer, layer.forward, eps)
    return pipe


if __name__ == "__main__":
    run_cli(load_mlu_pipeline, CONFIG, __doc__)
