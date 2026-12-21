"""Decompose an image into four RGBA layers with Qwen-Image-Layered on C500."""

from functools import partial
from unittest.mock import patch

import torch
from PIL import Image
from torchvision.transforms import InterpolationMode

from tianyi.models.qwen_image_layered import infer


def load_pipeline(load, config):
    pipe = load(config)
    processor = pipe.processor.image_processor
    resize = processor.resize

    def resize_caption(image, size, resample=None, antialias=True, **kwargs):
        # MACA torchvision 0.15 needs the tensor kernel for antialiased bicubic resize.
        if (
            image.device.type == "cpu"
            and image.dtype == torch.uint8
            and resample in (InterpolationMode.BICUBIC, Image.Resampling.BICUBIC)
            and antialias
            and not kwargs
        ):
            return torch.nn.functional.interpolate(
                image,
                size=(size.height, size.width),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        return resize(image, size, resample=resample, antialias=antialias, **kwargs)

    processor.resize = resize_caption
    return pipe


if __name__ == "__main__":
    with patch.object(
        infer, "load_pipeline", partial(load_pipeline, infer.load_pipeline)
    ):
        infer.main()
