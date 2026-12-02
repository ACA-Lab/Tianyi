"""Assess RGB color distributions after conditioning on shuffled source content."""

import numpy as np
from PIL import Image


def make_condition(image, seed):
    from controlnet_aux.shuffle import ContentShuffleDetector

    np.random.seed(seed)
    condition = ContentShuffleDetector()(
        image, detect_resolution=512, image_resolution=512
    )
    return condition.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)


def score(condition, generated):
    source = np.asarray(condition)
    image = np.asarray(generated)
    coefficients = []
    for channel in range(3):
        reference = np.histogram(source[:, :, channel], bins=32, range=(0, 256))[0]
        observed = np.histogram(image[:, :, channel], bins=32, range=(0, 256))[0]
        coefficients.append(
            float(
                np.sqrt(reference / reference.sum() * (observed / observed.sum())).sum()
            )
        )
    return {"rgb_coefficients": coefficients, "score": sum(coefficients) / 3}
