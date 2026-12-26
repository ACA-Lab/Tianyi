"""Generate images with Cornflower v7 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import unfold

from tianyi.models.cornflower_v7 import infer


def _project(layer, value):
    stride = layer.stride[0]
    batch, _, height, width = value.shape
    with torch.autocast(device_type=value.device.type, enabled=False):
        columns = unfold(value.float(), kernel_size=3, padding=1, stride=stride)
        scores = torch.matmul(layer.weight.float().flatten(1), columns)
        if layer.bias is not None:
            scores.add_(layer.bias.float().view(1, -1, 1))
        output = scores.reshape(
            batch,
            layer.out_channels,
            (height - 1) // stride + 1,
            (width - 1) // stride + 1,
        ).to(value.dtype)
    if value.is_contiguous(memory_format=torch.channels_last):
        return output.contiguous(memory_format=torch.channels_last)
    return output


def _use_projection(layer):
    return (
        type(layer) is nn.Conv2d
        and layer.weight.dtype == torch.float16
        and layer.kernel_size == (3, 3)
        and layer.stride in ((1, 1), (2, 2))
        and layer.padding == layer.dilation == (1, 1)
        and layer.groups == 1
        and layer.padding_mode == "zeros"
    )


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    for layer in pipe.unet.modules():
        if _use_projection(layer):
            layer.forward = partial(_project, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=infer.generate,
    )
