from contextlib import nullcontext

import torch
import torchvision


def autocast(dtype):
    if dtype == torch.float16:
        return torch.autocast("npu", dtype=dtype)
    return nullcontext()


def deform_conv2d(**kwargs):
    device = kwargs["input"].device
    inputs = {
        key: value.cpu().float() if torch.is_tensor(value) else value
        for key, value in kwargs.items()
    }
    return torchvision.ops.deform_conv2d(**inputs).to(device)


def extract_patches(images, topleft, size):
    """Gather only the tracked windows without materializing two unfolds on NPU."""
    _, channels, height, width = images.shape
    axis = torch.arange(size, device=images.device, dtype=torch.int32)
    offsets = (axis[:, None] * width + axis).flatten()
    starts = topleft[..., 1] * width + topleft[..., 0]
    patches = []
    for frame, locations in zip(images, starts):
        indices = (locations[:, None] + offsets).flatten().long()
        pixels = frame.reshape(channels, height * width).index_select(1, indices)
        patches.append(pixels.reshape(channels, -1, size, size).permute(1, 0, 2, 3))
    return torch.stack(patches)
