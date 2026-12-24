"""Preserve SDXL's FP16 GroupNorm statistics and convolution rounding."""

from functools import wraps
from struct import pack, unpack
from types import SimpleNamespace
from unittest.mock import patch

from torch.nn import functional as F

from tianyi.platforms.MLU_590.comfy_sdxl import half_mlu
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.group_norm import centered_group_norm

conv2d = F.conv2d
group_norm = F.group_norm


def half_affine(input, weight, bias):
    return half_mlu(input) and all(
        param is not None and param.dtype == input.dtype for param in (weight, bias)
    )


@wraps(group_norm)
def normalize(input, num_groups, weight=None, bias=None, eps=1e-5):
    if not half_affine(input, weight, bias):
        return group_norm(input, num_groups, weight, bias, eps)
    affine = SimpleNamespace(num_groups=num_groups, weight=weight, bias=bias, eps=eps)
    return centered_group_norm(affine, unpack("e", pack("e", eps))[0], input)


@wraps(conv2d)
def convolve(input, weight, bias=None, *args, **kwargs):
    if not half_affine(input, weight, bias):
        return conv2d(input, weight, bias, *args, **kwargs)
    # Round the convolution result to FP16 before adding the channel bias.
    result = conv2d(input, weight, None, *args, **kwargs)
    return result + bias.view(1, -1, 1, 1)


def prepare():
    from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel

    UNetModel.forward = patch.object(F, "conv2d", convolve)(UNetModel.forward)


if __name__ == "__main__":
    with patch.object(F, "group_norm", normalize):
        run(prepare)
