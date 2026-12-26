"""Compute the fixed pose features once per XFlux request."""

from functools import partial

import torch
from torch.nn import functional as F

from tianyi.platforms.MUXI_C500._matmul import matmul


def pack(x, rows):
    return F.pad(x, (0, -x.size(-1) % 8)).reshape(rows, -1)


def convolve(layer, x):
    stride = layer.stride[0]
    height, width = x.size(2) // stride, x.size(3) // stride
    patches = F.pad(x, (1, 1, 1, 1)).unfold(2, 3, stride).unfold(3, 3, stride)
    patches = pack(patches.permute(0, 2, 3, 4, 5, 1), height * width)
    kernel = pack(layer.weight.cpu().permute(0, 2, 3, 1), layer.out_channels)
    features = matmul(patches, kernel.T).bfloat16() + layer.bias.cpu()
    return features.view(1, height, width, -1).permute(0, 3, 1, 2).contiguous()


def text_modulation(layer, x):
    with torch.autocast(x.device.type, enabled=False):
        return F.linear(x.float(), layer.weight.float()).to(x.dtype) + layer.bias


def install(net):
    layers = net.input_hint_block
    linear = net.pos_embed_input
    previous = features = projection = None

    def hint(image):
        nonlocal previous, features, projection
        if image is not previous:
            x = image.cpu().contiguous()
            for layer in layers:
                x = (
                    convolve(layer, x)
                    if isinstance(layer, torch.nn.Conv2d)
                    else layer(x)
                )
            previous, features, projection = image, x.to(image.device), None
        return features

    def project(x):
        nonlocal projection
        if projection is None:
            y = matmul(x[0], linear.weight.T) + linear.bias.cpu().float()
            projection = y.bfloat16().unsqueeze(0).to(x.device)
        return projection

    layers.forward = hint
    linear.forward = project
    for block in net.double_blocks:
        layer = block.txt_mod.lin
        layer.forward = partial(text_modulation, layer)
