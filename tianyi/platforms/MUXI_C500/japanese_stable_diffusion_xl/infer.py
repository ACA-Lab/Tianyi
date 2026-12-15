"""Generate images with Japanese Stable Diffusion XL on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models.japanese_stable_diffusion_xl import infer as reference
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.all_in_one_pixel_model.infer import unet_group_norm


def spatial_conv(layer):
    # Accumulate the 3×3 filters in FP32 and round once after adding the bias.
    weight = layer.weight.detach().float().flatten(1)
    bias = layer.bias.detach().float()

    def forward(image):
        columns = F.unfold(image.float(), 3, padding=1, stride=layer.stride)
        result = F.linear(columns.transpose(1, 2).contiguous(), weight, bias)
        height = (image.size(2) - 1) // layer.stride[0] + 1
        return (
            result.transpose(1, 2)
            .reshape(image.size(0), layer.out_channels, height, -1)
            .contiguous()
            .half()
        )

    return forward


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = reference.load_pipeline(config)
    unet = pipe.unet
    layers = [unet.down_blocks[1].downsamplers[0].conv, unet.conv_out]
    for block in (unet.down_blocks[2], unet.mid_block, unet.up_blocks[0]):
        for resnet in block.resnets:
            layers.extend((resnet.conv1, resnet.conv2))
    for layer in layers:
        layer.forward = spatial_conv(layer)
    for layer in unet.modules():
        if type(layer) is torch.nn.GroupNorm:
            layer.forward = partial(unet_group_norm, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(reference.__file__).with_name("config.json"), __doc__)
