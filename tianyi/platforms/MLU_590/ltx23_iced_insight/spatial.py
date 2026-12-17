"""Reflect the spatial axes of LTX video latents without a 5D reflection kernel."""

import torch
from torch import nn
from torch.nn import functional as F


def reflect_spatial(x):
    # The causal convolution handles time separately. Mirror one pixel on each side.
    for axis in (4, 3):
        indices = torch.arange(x.size(axis), device=x.device)
        indices = torch.cat((indices[1:2], indices, indices[-2:-1]))
        x = x.index_select(axis, indices)
    return x


class SpatialReflectConv3d(nn.Conv3d):
    def _conv_forward(self, input, weight, bias):
        if input.device.type != "mlu" or self.padding_mode != "reflect":
            return super()._conv_forward(input, weight, bias)
        if tuple(self._reversed_padding_repeated_twice) != (1, 1, 1, 1, 0, 0):
            raise ValueError("Expected one pixel of spatial padding")
        return F.conv3d(
            reflect_spatial(input),
            weight,
            bias,
            self.stride,
            0,
            self.dilation,
            self.groups,
        )
