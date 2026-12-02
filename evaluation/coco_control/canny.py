"""COCO Canny conditioning and the recorded two-pixel-tolerant edge F1."""

import cv2
import numpy as np
from PIL import Image


def edges(image):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, 100, 200)


def make_condition(source, _seed):
    return Image.fromarray(edges(source)).convert("RGB")


def score(condition, generated):
    reference = np.asarray(condition.convert("L")) > 0
    prediction = edges(generated) > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    near_reference = cv2.dilate(reference.astype(np.uint8), kernel) > 0
    near_prediction = cv2.dilate(prediction.astype(np.uint8), kernel) > 0
    precision = float((prediction & near_reference).sum() / max(1, prediction.sum()))
    recall = float((reference & near_prediction).sum() / max(1, reference.sum()))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "score": f1}
