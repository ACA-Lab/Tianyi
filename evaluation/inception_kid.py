"""Extract torchvision Inception-v3 image features and compute polynomial KID."""

import numpy as np
import torch
from PIL import Image
from torchvision.models import Inception_V3_Weights, inception_v3


def load_model(device="cuda"):
    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    model.transform_input = False
    model.fc = torch.nn.Identity()
    return model.eval().to(device)


@torch.inference_mode()
def features(model, transform, paths):
    device = next(model.parameters()).device
    rows = []
    for path in paths:
        with Image.open(path) as image:
            batch = transform(image.convert("RGB")).unsqueeze(0).to(device)
        rows.append(model(batch).cpu().numpy()[0].astype(np.float64))
    features = np.stack(rows)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite Inception-v3 feature")
    return features


def kid(reference, generated):
    dimensions = reference.shape[1]
    xx = (reference @ reference.T / dimensions + 1) ** 3
    yy = (generated @ generated.T / dimensions + 1) ** 3
    xy = (reference @ generated.T / dimensions + 1) ** 3
    n, m = len(reference), len(generated)
    return float(
        (xx.sum() - np.trace(xx)) / (n * (n - 1))
        + (yy.sum() - np.trace(yy)) / (m * (m - 1))
        - 2 * xy.mean()
    )
