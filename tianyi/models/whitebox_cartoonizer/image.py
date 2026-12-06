"""Image preprocessing and PNG output shared by the White-box runtimes."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def prepare_image(path):
    with Image.open(path) as source:
        bgr = np.asarray(source.convert("RGB"))[:, :, ::-1]
    height, width = bgr.shape[:2]
    if min(height, width) > 720:
        if height > width:
            height, width = int(720 * height / width), 720
        else:
            height, width = 720, int(720 * width / height)
    if min(height, width) < 8:
        raise ValueError("The image must be at least 8 pixels in each dimension")
    resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    cropped = resized[: height // 8 * 8, : width // 8 * 8]
    return cropped.astype(np.float32)[None] / 127.5 - 1.0


def save_image(result, path):
    pixels = np.clip((result[0] + 1.0) * 127.5, 0, 255).astype(np.uint8)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)).save(output)
