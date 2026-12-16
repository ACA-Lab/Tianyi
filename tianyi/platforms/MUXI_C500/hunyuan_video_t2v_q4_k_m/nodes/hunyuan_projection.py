"""Run HunyuanVideo's BF16 patch projection with grouped accumulation."""

import ctypes
from functools import wraps

import torch
from comfy.model_base import BaseModel

NODE_CLASS_MAPPINGS = {}
project = ctypes.CDLL("/opt/tianyi/hunyuan-video.so").project
project.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
project.restype = None


def project_patches(x, weight, bias, autopad=None):
    batch, channels, frames, height, width = x.shape
    rows, cols = height // 2, width // 2
    # Each 2 x 2 patch stores the 16 channels of each pixel together.
    patches = x.cpu().reshape(batch, channels, frames, rows, 2, cols, 2)
    patches = patches.permute(0, 2, 3, 5, 4, 6, 1).reshape(-1, 64).float().contiguous()
    kernels = weight.cpu().reshape(-1, channels, 4).transpose(1, 2).reshape(-1, 64)
    bias = bias.cpu()
    output = torch.empty(
        (batch, len(bias), frames * rows * cols), dtype=x.dtype, device="cpu"
    )
    block = torch.empty((len(patches), 512), dtype=torch.float32, device="cpu")
    for start in range(0, len(bias), 512):
        chunk = slice(start, start + 512)
        weights = kernels[chunk].T.float().contiguous()
        project(patches.data_ptr(), weights.data_ptr(), block.data_ptr(), len(patches))
        # Round before the bias addition, as in the BF16 convolution.
        values = block.bfloat16() + bias[chunk]
        output[:, chunk] = values.view(batch, -1, 512).transpose(1, 2)
    return output.view(batch, -1, frames, rows, cols).to(x.device)


apply_model = BaseModel._apply_model


@wraps(apply_model)
def apply_hunyuan(self, *args, **kwargs):
    layer = self.diffusion_model.img_in.proj
    original = layer._conv_forward
    layer._conv_forward = project_patches
    try:
        return apply_model(self, *args, **kwargs)
    finally:
        layer._conv_forward = original


BaseModel._apply_model = apply_hunyuan
