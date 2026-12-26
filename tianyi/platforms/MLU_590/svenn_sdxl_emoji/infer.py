"""Generate images with the SvenN SDXL Emoji LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/svenn_sdxl_emoji/config.json"


def group_norm(layer, original, inputs):
    if (
        inputs.device.type != "mlu"
        or inputs.ndim != 4
        or inputs.dtype != torch.float16
        or layer.weight is None
        or layer.bias is None
    ):
        return original(inputs)
    batch, channels, _, _ = inputs.shape
    groups = layer.num_groups
    values = inputs.float().reshape(batch, groups, -1)
    variance, mean = torch.var_mean(values, dim=-1, correction=0, keepdim=True)

    # Match the archived FP16 storage boundaries before the unfused affine.
    eps = torch.tensor(layer.eps, device=inputs.device, dtype=torch.float16).float()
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
    for module in (
        "apex",
        "bitsandbytes",
        "deepspeed",
        "transformer_engine",
        "xformers",
    ):
        sys.modules[module] = None

    from tianyi.models.svenn_sdxl_emoji.infer import load_emoji_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(4)
    set_precision()
    pipe = load_emoji_pipeline(config, "mlu:0")
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer, layer.forward)
    return pipe


if __name__ == "__main__":
    run_cli(load_mlu_pipeline, CONFIG, __doc__)
