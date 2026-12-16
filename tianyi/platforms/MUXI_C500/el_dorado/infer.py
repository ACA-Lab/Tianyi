"""Generate images with El Dorado on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.el_dorado import infer
from tianyi.platforms.MUXI_C500.ldm_text2im_large_256.infer import group_norm
from tianyi.platforms.MUXI_C500.pattern_diffusion.infer import (
    clip_layer_norm,
    widen_residual,
)


def conv3x3(layer, channels_first, x):
    patches = F.unfold(x, 3, padding=layer.padding, stride=layer.stride)
    rows = patches.transpose(1, 2).reshape(-1, patches.size(1))
    output = F.linear(rows, layer.weight.flatten(1), layer.bias)
    height, width = x.shape[-2:]
    image = output.view(
        len(x), height // layer.stride[0], width // layer.stride[1], layer.out_channels
    ).permute(0, 3, 1, 2)
    return image.contiguous() if channels_first else image


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    clip = pipe.text_encoder.text_model
    clip.encoder.layers[0].register_forward_pre_hook(widen_residual)
    for layer in clip.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(clip_layer_norm, layer)

    # Only the second downsampler returned a contiguous NCHW tensor on C500.
    downsample = pipe.unet.down_blocks[1].downsamplers[0].conv
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer)
        elif isinstance(layer, torch.nn.Conv2d) and layer.kernel_size == (3, 3):
            layer.forward = partial(conv3x3, layer, layer is downsample)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
