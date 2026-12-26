"""Generate images with e621 Rising v3 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from diffusers.models.resnet import ResnetBlock2D

from tianyi.models.e621_rising_v3 import infer
from tianyi.platforms.MUXI_C500.t2i_adapter_openpose_sdxl.infer import conv3x3


def group_norm(layer, x):
    batch, channels = x.shape[:2]
    groups = layer.num_groups
    values = x.float()
    variance, mean = torch.var_mean(
        values.reshape(batch, groups, -1), dim=-1, correction=0
    )
    # Round the two group statistics before the FP32 channel affine step.
    mean = mean.half().float()
    inv_std = (variance + layer.eps).rsqrt().half().float()
    shape = (batch, groups, channels // groups)
    scale = inv_std[..., None].expand(shape).reshape(batch, channels, 1, 1)
    scale = scale * layer.weight.float().view(1, channels, 1, 1)
    offset = mean[..., None].expand(shape).reshape_as(scale)
    bias = layer.bias.float().view(1, channels, 1, 1) - offset * scale
    return torch.addcmul(bias, values, scale).half()


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    for layer in pipe.unet.modules():
        if isinstance(layer, ResnetBlock2D):
            for norm in (layer.norm1, layer.norm2):
                norm.forward = partial(group_norm, norm)
        elif isinstance(layer, torch.nn.Conv2d) and layer.kernel_size == (3, 3):
            layer.forward = partial(conv3x3, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
