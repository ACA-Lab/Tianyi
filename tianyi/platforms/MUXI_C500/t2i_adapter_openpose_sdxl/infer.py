"""Generate images from pose maps with the SDXL T2I Adapter on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models.t2i_adapter_openpose_sdxl import infer


def group_norm(layer, x):
    groups = layer.num_groups
    values = x.float().reshape(len(x), groups, -1, x.shape[2] * x.shape[3])
    mean = values.mean((2, 3), keepdim=True).half().float()
    variance = values.var((2, 3), correction=0, keepdim=True)
    inv_std = (variance + layer.eps).rsqrt().half().float()
    scale = inv_std * layer.weight.float().view(1, groups, -1, 1)
    bias = layer.bias.float().view(1, groups, -1, 1) - scale * mean
    # Round the affine result once to FP32 before returning to FP16.
    output = values.double() * scale.double() + bias.double()
    return output.float().half().view_as(x).contiguous()


def conv3x3(layer, x):
    patches = F.unfold(x, 3, padding=layer.padding, stride=layer.stride)
    output = F.linear(patches.transpose(1, 2).contiguous(), layer.weight.flatten(1))
    height, width = x.shape[-2:]
    output = output.transpose(1, 2).reshape(
        len(x), layer.out_channels, height // layer.stride[0], width // layer.stride[1]
    )
    # The C500 run adds bias after the FP16 projection in NCHW order.
    return output.contiguous() + layer.bias[None, :, None, None]


def load_adapter(config):
    pipe = infer.load_adapter(config)
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer)
        elif isinstance(layer, torch.nn.Conv2d) and layer.kernel_size == (3, 3):
            layer.forward = partial(conv3x3, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_adapter,
        infer.generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
