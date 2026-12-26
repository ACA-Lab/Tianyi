"""Use FP32 arithmetic for Illustrij's SDXL downsampling convolution on C500."""

from functools import wraps

import torch
from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel

NODE_CLASS_MAPPINGS = {}
unet_forward = UNetModel.forward


@wraps(unet_forward)
def forward(model, *args, **kwargs):
    downsample = model.input_blocks[6][0].op
    conv_forward = downsample._conv_forward

    def conv_fp32(image, weight, bias):
        allow_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            with torch.autocast(image.device.type, enabled=False):
                bias = bias.float() if bias is not None else None
                return conv_forward(image.float(), weight.float(), bias).to(image.dtype)
        finally:
            torch.backends.cudnn.allow_tf32 = allow_tf32

    downsample._conv_forward = conv_fp32
    try:
        return unet_forward(model, *args, **kwargs)
    finally:
        del downsample._conv_forward


UNetModel.forward = forward
