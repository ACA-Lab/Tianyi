"""Match the two FP32 bicubic passes used for FlexiAct conditioning frames."""

import numpy as np
import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.a100_noise import multiply_add


def resize_rows(image, size):
    height, width, channels = image.shape
    if height == size:
        return image.astype(np.float32, copy=False)
    # Interpolating the identity gives each output row's antialias filter.
    basis = torch.eye(height).reshape(1, 1, height, height)
    weights = F.interpolate(
        basis, size=(height, size), mode="bicubic", align_corners=False, antialias=True
    )[0, 0].T.numpy()
    rows, indices = np.nonzero(weights)
    counts = np.bincount(rows)
    start = counts.cumsum() - counts
    output = np.zeros((size, width, channels), np.float32)
    for tap in range(counts.max()):
        active = np.flatnonzero(counts > tap)
        source = indices[start[active] + tap]
        scale = weights[active, source, None, None]
        output[active] = multiply_add(image[source], scale, output[active])
    return output


def resize(image, size, interpolation):
    if interpolation.value != "bicubic" or image.dtype != torch.uint8:
        raise ValueError("Expected a byte image and bicubic interpolation")
    height, width = size
    pixels = image[0].permute(2, 1, 0).numpy()
    horizontal = resize_rows(pixels, width)
    resized = resize_rows(horizontal.transpose(1, 0, 2), height)
    pixels = np.rint(resized.clip(0, 255)).astype(np.uint8)
    return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
