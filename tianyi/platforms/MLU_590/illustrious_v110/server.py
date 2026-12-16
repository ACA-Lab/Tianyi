"""Apply the Illustrious FP16 operators inside the ComfyUI server."""

from functools import wraps
from struct import pack, unpack
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.modules.utils import _pair

from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.group_norm import centered_group_norm

conv2d = F.conv2d
group_norm = F.group_norm
layer_norm = F.layer_norm
gelu = F.gelu


def half_mlu(value):
    return value.device.type == "mlu" and value.dtype == torch.float16


@wraps(conv2d)
def unet_conv(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if (
        not half_mlu(input)
        or weight.shape[2:] != (3, 3)
        or bias is None
        or weight.dtype != input.dtype
        or bias.dtype != input.dtype
        or groups != 1
        or _pair(dilation) != (1, 1)
    ):
        return conv2d(input, weight, bias, stride, padding, dilation, groups)

    # Round each 3 x 3 dot product to FP16 before adding the channel bias.
    patches = F.unfold(input, kernel_size=3, stride=stride, padding=padding)
    rows = patches.transpose(1, 2).reshape(-1, patches.shape[1])
    output = F.linear(rows, weight.flatten(1)) + bias
    height = (input.shape[2] + 2 * _pair(padding)[0] - 3) // _pair(stride)[0] + 1
    output = output.view(input.shape[0], height, -1, weight.shape[0]).permute(
        0, 3, 1, 2
    )
    if input.is_contiguous(memory_format=torch.channels_last):
        return output
    return output.contiguous()


@wraps(group_norm)
def normalize_groups(input, num_groups, weight=None, bias=None, eps=1e-5):
    if (
        not half_mlu(input)
        or weight is None
        or bias is None
        or weight.dtype != input.dtype
        or bias.dtype != input.dtype
    ):
        return group_norm(input, num_groups, weight, bias, eps)
    affine = SimpleNamespace(num_groups=num_groups, weight=weight, bias=bias)
    return centered_group_norm(
        affine, unpack("e", pack("e", eps))[0], input, compensate=True
    )


@wraps(layer_norm)
def normalize_channels(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    if not half_mlu(input) or tuple(normalized_shape) != input.shape[-1:]:
        return layer_norm(input, normalized_shape, weight, bias, eps)
    value = input.float()
    centered = value - value.mean(-1, keepdim=True)
    output = centered * torch.rsqrt((centered * centered).mean(-1, keepdim=True) + eps)
    if weight is not None:
        output = output * weight.float()
    if bias is not None:
        output = output + bias.float()
    return output.half()


@wraps(gelu)
def activate(input, approximate="none"):
    if not half_mlu(input) or approximate != "none":
        return gelu(input, approximate=approximate)
    value = input.float()
    return (value * 0.5 * (1 + torch.erf(value * 0.7071067811865476))).half()


def prepare():
    from comfy import model_management
    from comfy.k_diffusion import sampling

    use_bf16 = model_management.should_use_bf16
    sample_euler = sampling.sample_euler

    def supports_bf16(device=None, *args, **kwargs):
        target = model_management.get_torch_device() if device is None else device
        if torch.device(target).type == "mlu":
            return (
                not model_management.FORCE_FP32
                and torch.mlu.get_device_properties(target).major > 3
            )
        return use_bf16(device, *args, **kwargs)

    @wraps(sample_euler)
    def euler(*args, **kwargs):
        with patch.object(F, "conv2d", unet_conv):
            return sample_euler(*args, **kwargs)

    model_management.should_use_bf16 = supports_bf16
    F.group_norm = normalize_groups
    F.layer_norm = normalize_channels
    F.gelu = activate
    sampling.sample_euler = euler


if __name__ == "__main__":
    run(prepare)
