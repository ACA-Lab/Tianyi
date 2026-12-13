"""Run ControlNet 1.1 MLSD with a straight-line map on MetaX C500."""

from functools import partial
from pathlib import Path

import torch.nn.functional as F
from torch import nn

from tianyi.models.controlnet_sd15_mlsd_coco25 import infer as reference
from tianyi.models.image_to_image import run_cli


def embedding_conv(layer, image):
    # Use the C500 FP16 matrix kernel for the line encoder's padded 3x3 filters.
    patches = F.unfold(image, 3, padding=layer.padding, stride=layer.stride)
    rows = patches.transpose(1, 2).reshape(-1, patches.size(1))
    pixels = F.linear(rows, layer.weight.flatten(1)) + layer.bias
    height = (image.size(2) - 1) // layer.stride[0] + 1
    return pixels.view(image.size(0), height, -1, layer.out_channels).permute(
        0, 3, 1, 2
    )


def load_pipeline(config):
    pipe = reference.load_pipeline(config)
    for layer in pipe.controlnet.controlnet_cond_embedding.modules():
        if isinstance(layer, nn.Conv2d):
            layer.forward = partial(embedding_conv, layer)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        reference.generate,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )
