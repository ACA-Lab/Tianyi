"""Generate images with WAI Illustrious v8.0 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models.wai_illustrious_v80 import infer
from tianyi.platforms.MUXI_C500.clip_norm import clip_layer_norm


def conv3x3(layer, x):
    patches = F.unfold(x.float(), 3, padding=layer.padding, stride=layer.stride)
    output = layer.weight.float().flatten(1) @ patches
    output = output + layer.bias.float().view(1, -1, 1)
    height, width = x.shape[-2:]
    output = output.view(
        len(x), layer.out_channels, height // layer.stride[0], width // layer.stride[1]
    )
    return output.half().contiguous(memory_format=torch.channels_last)


def spatial_convolutions(unet):
    yield unet.down_blocks[1].downsamplers[0].conv
    for block in (unet.down_blocks[2], unet.mid_block, unet.up_blocks[0]):
        for resnet in block.resnets:
            yield resnet.conv1
            yield resnet.conv2
    yield unet.conv_out


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    for layer in pipe.text_encoder_2.text_model.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(clip_layer_norm, layer)
    for layer in spatial_convolutions(pipe.unet):
        layer.forward = partial(conv3x3, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
