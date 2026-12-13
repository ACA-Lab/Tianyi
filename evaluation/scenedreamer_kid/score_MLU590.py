"""Extract torchvision Inception-v3 image features and compute polynomial KID."""

import json
from pathlib import Path

import numpy as np
import torch
import torch_mlu  # noqa: F401
from PIL import Image
from torchvision.models import Inception_V3_Weights, inception_v3

from evaluation.scenedreamer_kid.evaluate_MLU590 import REFERENCES, SEEDS
from tianyi.platforms.MLU_590.precision import set_precision


def load_model():
    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    model.transform_input = False
    model.fc = torch.nn.Identity()
    return model.eval().to("mlu:0")


@torch.inference_mode()
def features(model, transform, paths):
    rows = []
    for path in paths:
        with Image.open(path) as image:
            batch = transform(image.convert("RGB")).unsqueeze(0).to("mlu:0")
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


def score(root):
    set_precision()
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = load_model()
    transform = weights.transforms()
    refs = json.loads(REFERENCES.read_text())
    reference = features(
        model, transform, [root / "reference" / row["file"] for row in refs]
    )
    generated = features(
        model,
        transform,
        [root / f"seed{seed}/camera_04/rgb_render/00000.png" for seed in SEEDS],
    )
    np.savez(root / "kid_features.npz", reference=reference, generated=generated)
    metrics = {
        "kid": kid(reference, generated),
        "n_reference": len(reference),
        "n_generated": len(generated),
    }
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    score(Path("/outputs"))
