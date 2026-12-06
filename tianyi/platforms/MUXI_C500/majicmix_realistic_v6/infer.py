"""Run majicMIX realistic v6 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn.functional import linear, unfold

from tianyi.models.majicmix_realistic_v6 import infer
from tianyi.models.text_to_image import run_cli


def downsample(layer, weight, bias, value):
    columns = unfold(
        value.float(), layer.kernel_size, layer.dilation, layer.padding, layer.stride
    )
    result = linear(columns.transpose(1, 2).contiguous(), weight, bias)
    # This 3x3 convolution uses stride 2 and padding 1.
    height, width = ((size + 1) // 2 for size in value.shape[-2:])
    return (
        result.transpose(1, 2)
        .reshape(value.shape[0], layer.out_channels, height, width)
        .contiguous()
        .to(value.dtype)
    )


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = infer.load_pipeline(config)
    layer = pipe.unet.down_blocks[1].downsamplers[0].conv
    weight = layer.weight.detach().float().flatten(1).contiguous()
    layer.forward = partial(downsample, layer, weight, layer.bias.detach().float())
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
