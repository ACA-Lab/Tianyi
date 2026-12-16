"""Edit images with ICEdit Normal LoRA on MetaX C500."""

from functools import partial
from pathlib import Path

from torch import nn
from torch.nn import functional as F

from tianyi.models.icedit_normal_lora import infer


def encoder_conv(layer, x):
    # Round the convolution to BF16 before adding the encoder bias.
    y = F.conv2d(
        x, layer.weight, None, layer.stride, layer.padding, layer.dilation, layer.groups
    )
    return y + layer.bias.view(1, -1, 1, 1)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    for layer in pipe.vae.encoder.modules():
        if isinstance(layer, nn.Conv2d) and layer.bias is not None:
            layer.forward = partial(encoder_conv, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
