"""Generate images with Japanese Stable Diffusion XL on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.complex_lineart.infer import group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def convolve(layer, weight, bias, x):
    # All selected kernels are 3 × 3 with one pixel of padding.
    patches = F.unfold(x.float(), 3, padding=1, stride=layer.stride)
    result = F.linear(patches.transpose(1, 2).contiguous(), weight, bias)
    height, width = x.shape[-2:]
    return (
        result.transpose(1, 2)
        .reshape(
            x.shape[0],
            layer.out_channels,
            (height - 1) // layer.stride[0] + 1,
            (width - 1) // layer.stride[1] + 1,
        )
        .contiguous()
        .to(x.dtype)
    )


def adapt_unet(unet):
    for layer in unet.modules():
        if type(layer) is torch.nn.GroupNorm:
            layer.forward = partial(group_norm, layer)

    layers = [unet.down_blocks[1].downsamplers[0].conv, unet.conv_out]
    for block in (unet.down_blocks[2], unet.mid_block, unet.up_blocks[0]):
        for resnet in block.resnets:
            layers.extend((resnet.conv1, resnet.conv2))
    for layer in layers:
        weight = layer.weight.detach().float().flatten(1).contiguous()
        bias = layer.bias.detach().float()
        layer.forward = partial(convolve, layer, weight, bias)


def load_pipeline(config):
    from tianyi.models.japanese_stable_diffusion_xl import infer

    pipe = infer.load_pipeline(config, device="mlu:0")
    adapt_unet(pipe.unet)
    return pipe


def main():
    for module in ("bitsandbytes", "apex"):
        sys.modules[module] = None
    prepare_runtime()
    torch.set_num_threads(4)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/japanese_stable_diffusion_xl/config.json"
    )
    run_cli(load_pipeline, config, __doc__)


if __name__ == "__main__":
    main()
