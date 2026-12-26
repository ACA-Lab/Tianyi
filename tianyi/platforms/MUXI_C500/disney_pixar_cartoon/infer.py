"""Run Disney Pixar Cartoon on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import Conv2d
from torch.nn.functional import unfold

from tianyi.models.disney_pixar_cartoon import infer
from tianyi.models.text_to_image import run_cli


def project_convolution(layer, value):
    batch, _, height, width = value.shape
    stride = layer.stride[0]
    with torch.autocast(device_type=value.device.type, enabled=False):
        columns = unfold(value.float(), kernel_size=3, padding=1, stride=stride)
        result = layer.weight.float().flatten(1) @ columns
        result = result.reshape(
            batch,
            layer.out_channels,
            (height - 1) // stride + 1,
            (width - 1) // stride + 1,
        ).to(value.dtype)
        # The accepted C500 path rounds the convolution before adding the FP16 bias.
        if layer.bias is not None:
            result.add_(layer.bias.view(1, -1, 1, 1))
    if value.is_contiguous(memory_format=torch.channels_last):
        return result.contiguous(memory_format=torch.channels_last)
    return result


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = infer.load_pipeline(config)
    for layer in pipe.unet.modules():
        if (
            type(layer) is Conv2d
            and layer.weight.dtype == torch.float16
            and layer.kernel_size == (3, 3)
            and layer.stride in ((1, 1), (2, 2))
            and layer.padding == (1, 1)
            and layer.dilation == (1, 1)
            and layer.groups == 1
            and layer.padding_mode == "zeros"
        ):
            layer.forward = partial(project_convolution, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
