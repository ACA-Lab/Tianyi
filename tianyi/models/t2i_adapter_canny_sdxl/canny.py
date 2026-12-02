"""Prepare the two-resolution RGB Canny map used by the SDXL adapter."""

import cv2
import numpy as np
from PIL import Image


def grid_size(width, height, resolution):
    scale = resolution / min(width, height)
    return round(width * scale / 64) * 64, round(height * scale / 64) * 64


def canny_image(image):
    size = grid_size(image.width, image.height, 384)
    method = cv2.INTER_LANCZOS4 if min(image.size) < 384 else cv2.INTER_AREA
    small = cv2.resize(np.asarray(image), size, interpolation=method)
    edges = cv2.Canny(small, 100, 200)
    rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    output_size = grid_size(*size, 1024)
    return Image.fromarray(cv2.resize(rgb, output_size, interpolation=cv2.INTER_LINEAR))
