"""Run StudioGhibli.Redmond V2 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.text_to_image import generate_image, run_cli


def group_norm(layer, eps, x):
    # CUDA stores the mean and inverse standard deviation in FP16.
    groups = layer.num_groups
    values = x.float().reshape(len(x), groups, -1)
    variance, mean = torch.var_mean(values, dim=-1, correction=0, keepdim=True)
    inv_std = (variance + eps).rsqrt().half().float()
    scale = inv_std * layer.weight.float().view(1, groups, -1)
    bias = layer.bias.float().view(1, groups, -1)
    offset = torch.addcmul(bias, -scale, mean.half().float())
    return torch.addcmul(
        offset.view(len(x), -1, 1, 1), x.float(), scale.view(len(x), -1, 1, 1)
    ).half()


def convolution(layer, x):
    # Round the convolution to FP16 before adding the bias.
    output = layer._conv_forward(x, layer.weight, None)
    return output + layer.bias[None, :, None, None]


def load(config):
    pipe = load_pipeline(config)
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            eps = torch.tensor(layer.eps, dtype=torch.float16).item()
            layer.forward = partial(group_norm, layer, eps)
        elif isinstance(layer, torch.nn.Conv2d) and layer.bias is not None:
            layer.forward = partial(convolution, layer)
    return pipe, config["prompt_suffix"]


def generate(model, prompt, **sampling):
    pipe, suffix = model
    return generate_image(pipe, prompt + suffix, **sampling)


if __name__ == "__main__":
    run_cli(load, Path(__file__).with_name("config.json"), __doc__, generate=generate)
