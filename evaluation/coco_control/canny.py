"""COCO Canny conditioning and the recorded two-pixel-tolerant edge F1."""

import cv2
import numpy as np
from PIL import Image

from .edge_f1 import tolerant_f1


def edges(image):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, 100, 200)


def make_condition(source, _seed):
    return Image.fromarray(edges(source)).convert("RGB")


def score(condition, generated):
    reference = np.asarray(condition.convert("L")) > 0
    prediction = edges(generated) > 0
    return tolerant_f1(reference, prediction)
