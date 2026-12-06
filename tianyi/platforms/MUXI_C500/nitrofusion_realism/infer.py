"""Generate an image with NitroSD-Realism on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn.functional import unfold

from tianyi.models.nitrofusion_realism import infer
from tianyi.models.text_to_image import run_cli


def downsample(layer, weight, bias, value):
    with torch.autocast("cuda", enabled=False):
        columns = unfold(
            value.float(),
            layer.kernel_size,
            layer.dilation,
            layer.padding,
            layer.stride,
        )
        result = weight @ columns
        result += bias[None, :, None]
    # The 3x3 convolution halves each spatial axis, rounding up.
    height, width = ((size + 1) // 2 for size in value.shape[-2:])
    return result.reshape(value.shape[0], layer.out_channels, height, width).to(
        value.dtype
    )


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = infer.load_pipeline(config)
    layer = pipe.unet.down_blocks[1].downsamplers[0].conv
    weight = layer.weight.detach().float().flatten(1)
    layer.forward = partial(downsample, layer, weight, layer.bias.detach().float())
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
