"""Generate images with Microscopic Diffusion on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models.microscopic_diffusion import infer
from tianyi.platforms.MUXI_C500._fp16_diffusion import spatial_convolutions


def linear_conv(layer, image, weight, bias):
    """Accumulate each patch in FP32 and apply the bias after the FP16 cast."""
    patches = F.unfold(image, 3, padding=layer.padding, stride=layer.stride)
    rows = patches.transpose(1, 2).float()
    channels = weight.shape[0]
    values = F.linear(rows, weight.reshape(channels, -1).float())
    result = values.half() + bias
    height = (image.size(2) + 2 * layer.padding[0] - 3) // layer.stride[0] + 1
    return (
        result.transpose(1, 2).reshape(image.size(0), channels, height, -1).contiguous()
    )


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for layer in spatial_convolutions(pipe.unet):
        layer._conv_forward = partial(linear_conv, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
