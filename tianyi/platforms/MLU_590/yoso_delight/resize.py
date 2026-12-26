"""Reproduce the PyTorch 2.6 CUDA half-precision bilinear antialiasing."""

import math

import torch
from diffusers.pipelines.marigold.marigold_image_processing import (
    MarigoldImageProcessor,
)


def filter_weights(source, target, device):
    scale = torch.tensor(source / target, device=device, dtype=torch.float32)
    support = max(source / target, 1.0)
    count = 2 * math.ceil(support) + 1
    center = scale * (torch.arange(target, device=device, dtype=torch.float32) + 0.5)
    start = torch.trunc(center - support + 0.5).long().clamp_min(0)
    size = torch.trunc(center + support + 0.5).long().clamp_max(source) - start
    offset = torch.arange(count, device=device)
    index = (start[:, None] + offset[None, :]).clamp(0, source - 1)
    valid = offset[None, :] < size[:, None]
    invscale = 1 / scale if source >= target else torch.ones_like(scale)
    distance = (
        (offset.float()[None, :] + (start.float() - center)[:, None]) + 0.5
    ) * invscale
    raw = torch.where(valid, (1 - distance.abs()).clamp_min(0), 0)
    total = torch.zeros(target, device=device, dtype=torch.float32)
    for tap in range(count):
        total = total + raw[:, tap]
    weights = raw.half()
    weights = torch.where(total[:, None] != 0, weights / total.half()[:, None], weights)
    return index, valid, weights


def resize_half(image, size):
    batch, channels, height, width = image.shape
    out_height, out_width = size
    if (height, width) == (out_height, out_width):
        return image.clone()

    index, valid, weights = filter_weights(width, out_width, image.device)
    horizontal = image.new_zeros(
        (batch, channels, height, out_width), dtype=torch.float32
    )
    for tap in range(index.shape[1]):
        product = image.index_select(3, index[:, tap]) * weights[:, tap].view(
            1, 1, 1, out_width
        )
        horizontal = horizontal + torch.where(
            valid[:, tap].view(1, 1, 1, out_width), product.float(), 0
        )

    # The CUDA op rounds products and the intermediate image to FP16.
    horizontal = horizontal.half()
    index, valid, weights = filter_weights(height, out_height, image.device)
    result = image.new_zeros(
        (batch, channels, out_height, out_width), dtype=torch.float32
    )
    for tap in range(index.shape[1]):
        product = horizontal.index_select(2, index[:, tap]) * weights[:, tap].view(
            1, 1, out_height, 1
        )
        result = result + torch.where(
            valid[:, tap].view(1, 1, out_height, 1), product.float(), 0
        )
    return result.half()


def install_antialiased_resize():
    original = MarigoldImageProcessor.resize_antialias

    def resize(image, size, mode, is_aa=True):
        if (
            image.device.type == "mlu"
            and image.dtype == torch.float16
            and mode == "bilinear"
            and is_aa
        ):
            return resize_half(image, size)
        return original(image, size, mode, is_aa)

    MarigoldImageProcessor.resize_antialias = staticmethod(resize)
