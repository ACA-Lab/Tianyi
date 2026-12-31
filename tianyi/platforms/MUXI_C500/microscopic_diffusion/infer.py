"""Run the archived Microscopic Diffusion UNet convolutions on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models.microscopic_diffusion import infer
from tianyi.models.text_to_image import generate_image


def linear_conv(layer, image, weight, bias):
    """Accumulate each patch in FP32 and apply the bias after the FP16 cast."""
    if not image.dtype == weight.dtype == bias.dtype == torch.float16:
        raise TypeError("The C500 convolution expects FP16 inputs, weights and bias")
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
    layers = [
        layer
        for layer in pipe.unet.modules()
        if isinstance(layer, torch.nn.Conv2d)
        and layer.kernel_size == (3, 3)
        and layer.groups == 1
        and layer.dilation == (1, 1)
        and layer.padding_mode == "zeros"
        and layer.bias is not None
    ]
    if len(layers) != 52:
        raise ValueError(f"Expected 52 archived UNet convolutions, got {len(layers)}")
    for layer in layers:
        layer._conv_forward = partial(linear_conv, layer)
    return pipe


def generate(pipe, prompt, **sampling):
    return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
