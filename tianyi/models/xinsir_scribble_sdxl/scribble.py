"""Extract the binary control lines used in the SDXL scribble protocol."""

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_dilation, binary_propagation


def scribble_condition(image):
    square = image.resize((512, 512), Image.Resampling.BICUBIC)
    blur = square.convert("L").filter(ImageFilter.GaussianBlur(radius=1.2))
    gray = np.pad(np.asarray(blur, dtype=np.float32), 1, mode="edge")
    horizontal = (
        gray[1:-1, 2:]
        - gray[1:-1, :-2]
        + 2 * (gray[2:, 2:] - gray[2:, :-2])
        + gray[2:, 1:-1]
        - gray[:-2, 1:-1]
    ) / 4.0
    vertical = (
        gray[2:, 1:-1]
        - gray[:-2, 1:-1]
        + 2 * (gray[2:, 2:] - gray[:-2, :-2])
        + gray[2:, :-2]
        - gray[:-2, :-2]
    ) / 4.0
    magnitude = np.hypot(horizontal, vertical)
    angle = (np.rad2deg(np.arctan2(vertical, horizontal)) + 180) % 180
    neighbors = np.pad(magnitude, 1)
    maxima = np.zeros_like(magnitude)
    sectors = [
        ((angle < 22.5) | (angle >= 157.5), neighbors[1:-1, 2:], neighbors[1:-1, :-2]),
        ((angle >= 22.5) & (angle < 67.5), neighbors[:-2, 2:], neighbors[2:, :-2]),
        ((angle >= 67.5) & (angle < 112.5), neighbors[:-2, 1:-1], neighbors[2:, 1:-1]),
        ((angle >= 112.5) & (angle < 157.5), neighbors[:-2, :-2], neighbors[2:, 2:]),
    ]
    for sector, before, after in sectors:
        keep = sector & (magnitude >= before) & (magnitude >= after)
        maxima[keep] = magnitude[keep]
    high = max(8.0, float(np.percentile(maxima[maxima > 0], 92)))
    low = max(2.0, high * 0.4)
    neighborhood = np.ones((3, 3), dtype=bool)
    edges = binary_propagation(
        maxima >= high, structure=neighborhood, mask=maxima >= low
    )
    strokes = binary_dilation(edges, structure=neighborhood)
    return Image.fromarray(np.where(strokes, 0, 255).astype(np.uint8)).convert("RGB")
