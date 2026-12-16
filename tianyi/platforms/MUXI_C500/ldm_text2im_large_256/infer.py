"""Generate 256-pixel images with CompVis LDM on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from diffusers.pipelines.latent_diffusion import pipeline_latent_diffusion
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.ldm_text2im_large_256 import infer
from tianyi.platforms.MUXI_C500.ldm_text2im_large_256.noise import normal


def draw_noise(shape, *, generator, device, dtype):
    offset = generator.get_offset()
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), offset, noise.numel())
    return noise.copy_(torch.from_numpy(values).view_as(noise))


def conv3x3(layer, x):
    patches = F.unfold(x, 3, padding=layer.padding, stride=layer.stride)
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        output = F.linear(
            patches.transpose(1, 2).float(), layer.weight.flatten(1).float()
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    output = output.half() + layer.bias
    height = (x.size(2) + 2 * layer.padding[0] - 3) // layer.stride[0] + 1
    return (
        output.transpose(1, 2)
        .reshape(len(x), layer.out_channels, height, -1)
        .contiguous()
    )


def group_norm(layer, x):
    groups = layer.num_groups
    values = x.float().reshape(len(x), groups, x.size(1) // groups, -1)
    mean = values.mean((2, 3), keepdim=True).half().float()
    variance = values.var((2, 3), correction=0, keepdim=True)
    inv_std = (variance + layer.eps).rsqrt().half().float()
    scale = inv_std * layer.weight.float().view(1, groups, -1, 1)
    bias = layer.bias.float().view(1, groups, -1, 1) - scale * mean
    return torch.addcmul(bias, values, scale).half().view_as(x)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer)
        elif isinstance(layer, torch.nn.Conv2d) and layer.kernel_size == (3, 3):
            layer.forward = partial(conv3x3, layer)
    return pipe


if __name__ == "__main__":
    with patch.object(pipeline_latent_diffusion, "randn_tensor", draw_noise):
        infer.run_cli(
            load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
