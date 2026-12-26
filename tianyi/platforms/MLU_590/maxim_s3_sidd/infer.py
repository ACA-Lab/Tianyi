"""Denoise an RGB image with MAXIM S-3 SIDD on MLU590."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from tianyi.models.image_to_image import run_cli


@lru_cache
def triangle_taps(source, target, device):
    scale = np.float32(target / source)
    centers = (np.arange(target, dtype=np.float32) + 0.5) / scale - 0.5
    distance = np.abs(centers[:, None] - np.arange(source, dtype=np.float32))
    weights = np.maximum(0, 1 - distance * min(np.float32(1), scale))
    weights *= np.float32(1) / weights.sum(axis=1, keepdims=True)

    valid = weights > 0
    start = valid.argmax(axis=1)
    taps = []
    for offset in range(valid.sum(axis=1).max()):
        indices = start + offset
        clipped = np.minimum(indices, source - 1)
        values = weights[np.arange(target), clipped]
        values[indices >= source] = 0
        taps.append(
            (torch.from_numpy(clipped).to(device), torch.from_numpy(values).to(device))
        )
    return taps


def resize_axis(image, axis, target):
    if image.size(axis) == target:
        return image
    shape = [1] * image.ndim
    shape[axis] = target
    # Preserve the FP32 addition order of TensorFlow ScaleAndTranslate.
    result = None
    for index, weight in triangle_taps(image.size(axis), target, image.device):
        term = image.index_select(axis, index) * weight.view(shape)
        result = term if result is None else result + term
    return result


class TriangleResize(nn.Module):
    def forward(self, value, roi=None, scales=None, sizes=None):
        _, _, height, width = sizes.tolist()
        return resize_axis(resize_axis(value, 2, height), 3, width)


def load_model(config):
    from tianyi.platforms.MLU_590.maxim_s3_gopro.infer import load_maxim

    return load_maxim(config["snapshot"], "maxim-s3-sidd", TriangleResize)


def denoise(model, request, sampling):
    from tianyi.platforms.MLU_590.maxim_s3_gopro.infer import restore_image

    with Image.open(request["image"]) as source:
        image = source.convert("RGB").resize((sampling["width"], sampling["height"]))
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    restore_image(model, image).save(output)


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/maxim_s3_sidd/config.json"
    run_cli(load_model, denoise, config, __doc__, prompt_required=False)
