"""Preserve the FP16 rounding points in the ControlNet and UNet."""

from functools import partial

import torch


def convolution(layer, x):
    result = layer._conv_forward(x, layer.weight, None)
    return result + layer.bias[None, :, None, None]


def group_norm(layer, x):
    batch, channels = x.shape[:2]
    groups = layer.num_groups
    variance, mean = torch.var_mean(
        x.float().reshape(batch, groups, -1), dim=-1, unbiased=False, keepdim=True
    )

    def expand(values):
        rounded = values.half().float()
        return rounded.expand(-1, -1, channels // groups).reshape(batch, channels, 1, 1)

    scale = (
        expand((variance + layer.eps).rsqrt())
        * layer.weight.float()[None, :, None, None]
    )
    shift = layer.bias.float()[None, :, None, None] - scale * expand(mean)
    return torch.addcmul(shift, x.float(), scale).half()


def install(net):
    for layer in net.modules():
        if type(layer) is torch.nn.Conv2d and layer.bias is not None:
            layer.forward = partial(convolution, layer)
        elif type(layer) is torch.nn.GroupNorm:
            layer.forward = partial(group_norm, layer)
