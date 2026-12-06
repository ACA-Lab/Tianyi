"""Prepare the ImageNet VQGAN's 256-pixel RGB input."""

from PIL import Image, ImageOps


def fit(image):
    return ImageOps.fit(
        image.convert("RGB"), (256, 256), method=Image.Resampling.LANCZOS
    )
