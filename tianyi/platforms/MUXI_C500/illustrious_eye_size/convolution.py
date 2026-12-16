"""Apply the Illustrious UNet bias after the FP16 projection on C500."""

from functools import partial

import torch
from torch.nn import functional as F


def conv3x3(layer, x, weight, bias):
    with torch.autocast(x.device.type, enabled=False):
        patches = F.unfold(x, 3, padding=layer.padding, stride=layer.stride)
        rows = patches.transpose(1, 2).reshape(-1, patches.size(1))
        output = F.linear(rows, weight.flatten(1)) + bias
    height, width = x.shape[-2:]
    return output.view(
        len(x), height // layer.stride[0], width // layer.stride[1], layer.out_channels
    ).permute(0, 3, 1, 2)


def split_bias(unet):
    for layer in unet.modules():
        if isinstance(layer, torch.nn.Conv2d) and layer.kernel_size == (3, 3):
            layer._conv_forward = partial(conv3x3, layer)
