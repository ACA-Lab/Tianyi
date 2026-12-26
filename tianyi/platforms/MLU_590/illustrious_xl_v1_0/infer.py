"""Generate images with Illustrious XL v1.0 on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/illustrious_xl_v1_0/config.json"


def group_norm(module, original, value):
    if (
        value.device.type != "mlu"
        or value.dtype != torch.float16
        or value.ndim != 4
        or module.weight is None
        or module.bias is None
    ):
        return original(value)

    batch, channels, _, _ = value.shape
    groups = module.num_groups
    grouped = value.float().reshape(batch, groups, -1)
    variance, mean = torch.var_mean(grouped, dim=-1, unbiased=False, keepdim=True)
    # Match the FP16 storage boundaries of the archived UNet GroupNorm path.
    eps = torch.tensor(module.eps, dtype=torch.float16, device=value.device).float()
    mean = mean.half().float()
    inv_std = torch.rsqrt(variance + eps).half().float()
    mean = mean.repeat_interleave(channels // groups, dim=1).reshape(
        batch, channels, 1, 1
    )
    inv_std = inv_std.repeat_interleave(channels // groups, dim=1).reshape(
        batch, channels, 1, 1
    )
    scale = inv_std * module.weight.float().reshape(1, channels, 1, 1)
    bias = module.bias.float().reshape(1, channels, 1, 1) - scale * mean
    return (value.float() * scale + bias).to(value.dtype)


def load_pipeline(config):
    from tianyi.platforms.MLU_590.stable_diffusion_xl import load_pipeline as load_sdxl

    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    pipe = load_sdxl(config, scheduler=None, upcast_vae=False)
    for module in pipe.unet.modules():
        if isinstance(module, torch.nn.GroupNorm):
            module.forward = partial(group_norm, module, module.forward)
    return pipe


def main():
    for optional_module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[optional_module] = None

    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
