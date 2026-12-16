"""Generate an image with Evt V4 Preview on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.evt_v4_preview import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.all_in_one_pixel_model.infer import (
    clip_projection,
    unet_group_norm,
)
from tianyi.platforms.MUXI_C500.pattern_diffusion.infer import clip_layer_norm


def conv3x3(layer, x):
    # Round the product to FP16 before adding the bias on the low-resolution path.
    patches = F.unfold(x.float(), 3, padding=1, stride=layer.stride)
    output = layer.weight.float().flatten(1) @ patches
    height, width = x.shape[-2:]
    output = output.view(
        len(x), layer.out_channels, height // layer.stride[0], width // layer.stride[1]
    )
    return output.half() + layer.bias[None, :, None, None]


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    clip = pipe.text_encoder.text_model
    for layer in clip.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(clip_layer_norm, layer)
    for block in clip.encoder.layers:
        attn = block.self_attn
        for layer in (attn.q_proj, attn.k_proj, attn.v_proj):
            layer.forward = partial(clip_projection, layer)

    unet = pipe.unet
    for layer in unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(unet_group_norm, layer)
    for block in (
        unet.down_blocks[1].downsamplers,
        unet.down_blocks[2],
        unet.down_blocks[3],
        unet.mid_block,
        unet.up_blocks[0],
        unet.up_blocks[1].resnets,
        unet.conv_out,
    ):
        for layer in block.modules():
            if isinstance(layer, torch.nn.Conv2d) and layer.kernel_size == (3, 3):
                layer.forward = partial(conv3x3, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
