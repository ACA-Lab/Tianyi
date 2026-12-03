"""Preserve Pillow 13's Lanczos pass order in older evaluation images."""

from PIL import Image, ImageOps


def vertical_first(source, target):
    horizontal = source[0] - target[0]
    vertical = source[1] - target[1]
    return vertical > 0 and vertical > 2 * horizontal


def fit_square(image, size):
    target = (size, size)
    if vertical_first(image.size, target):
        transposed = image.transpose(Image.Transpose.TRANSPOSE)
        cropped = ImageOps.fit(transposed, target, Image.Resampling.LANCZOS)
        return cropped.transpose(Image.Transpose.TRANSPOSE)
    return ImageOps.fit(image, target, Image.Resampling.LANCZOS)


def thumbnail(image, size):
    target = (size, size)
    resized = image.copy()
    resized.thumbnail(target, Image.Resampling.LANCZOS)
    if vertical_first(image.size, resized.size):
        portrait = image.transpose(Image.Transpose.TRANSPOSE)
        portrait.thumbnail(target, Image.Resampling.LANCZOS)
        return portrait.transpose(Image.Transpose.TRANSPOSE)
    return resized
