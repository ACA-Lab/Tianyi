"""Compare two binary edge maps with a morphological tolerance."""

import cv2
import numpy as np


def tolerant_f1(reference, prediction, kernel=None):
    if kernel is None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    near_reference = cv2.dilate(reference.astype(np.uint8), kernel) > 0
    near_prediction = cv2.dilate(prediction.astype(np.uint8), kernel) > 0
    precision = float((prediction & near_reference).sum() / max(1, prediction.sum()))
    recall = float((reference & near_prediction).sum() / max(1, reference.sum()))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "score": f1}
