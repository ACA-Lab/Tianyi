"""Run AltDiffusion-m9 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler

from tianyi.models.alt_diffusion_pipeline import load_pipeline as load_alt_diffusion
from tianyi.models.text_to_image import run_cli


def layer_norm_as_group(layer, value):
    # Normalize each row as one group to retain FP16 statistics.
    (channels,) = layer.normalized_shape
    rows = value.contiguous().view(-1, channels, 1, 1)
    output, _, _ = torch.native_group_norm(
        rows, layer.weight, layer.bias, rows.size(0), channels, 1, 1, layer.eps
    )
    return output.view_as(value)


def group_norm(layer, original, eps, value):
    if value.ndim != 4 or value.dtype != torch.float16:
        return original(value)

    x = value.contiguous()
    n, c, h, w = x.shape
    groups = layer.num_groups
    _, mean, inv_std = torch.native_group_norm(
        x, layer.weight, layer.bias, n, c, h * w, groups, eps
    )
    # Keep both affine operations in FP16 using the statistics from the native kernel.
    scale = layer.weight.view(1, groups, -1) * inv_std.view(n, groups, 1)
    offset = torch.addcmul(
        layer.bias.view(1, groups, -1), -scale, mean.view(n, groups, 1)
    )
    return torch.addcmul(offset.view(n, c, 1, 1), x, scale.view(n, c, 1, 1))


def convolution(layer, x):
    # Match the A100 rounding order by adding the bias after the FP16 convolution.
    output = layer._conv_forward(x, layer.weight, None)
    return output + layer.bias[None, :, None, None]


def load_pipeline(config):
    pipe = load_alt_diffusion(config)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    for model in (pipe.unet, pipe.text_encoder):
        for layer in model.modules():
            if type(layer) is torch.nn.LayerNorm:
                layer.forward = partial(layer_norm_as_group, layer)
    for model in (pipe.unet, pipe.vae):
        for layer in model.modules():
            if isinstance(layer, torch.nn.GroupNorm):
                eps = torch.tensor(layer.eps, dtype=torch.float16).item()
                layer.forward = partial(group_norm, layer, layer.forward, eps)
            elif isinstance(layer, torch.nn.Conv2d) and layer.bias is not None:
                layer.forward = partial(convolution, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
