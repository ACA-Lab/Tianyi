"""Generate line drawings with Complex Lineart on MLU590."""

from functools import partial
from pathlib import Path

import torch
from torch import nn

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_precision import convolve


def group_norm(layer, x):
    batch, channels = x.shape[:2]
    groups = layer.num_groups
    values = x.float().reshape(batch, groups, channels // groups, -1)
    # CUDA stores both moments in FP16 before the channel-wise affine transform.
    mean = values.mean((2, 3), keepdim=True).half().float()
    variance = values.var((2, 3), correction=0, keepdim=True)
    inv_std = (variance + layer.eps).rsqrt().half().float()
    scale = inv_std * layer.weight.float().view(1, groups, -1, 1)
    offset = layer.bias.float().view(1, groups, -1, 1) - scale * mean
    return torch.addcmul(offset, values, scale).half().reshape_as(x)


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.stable_diffusion import load_pipeline as load_sd

    pipe = load_sd(config, device="mlu:0")
    for model in (pipe.unet, pipe.vae):
        for layer in model.modules():
            if type(layer) is nn.Conv2d and layer.bias is not None:
                layer.forward = partial(convolve, layer)
            elif type(layer) is nn.GroupNorm:
                layer.forward = partial(group_norm, layer)
    return pipe


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "complex_lineart/config.json", __doc__)
