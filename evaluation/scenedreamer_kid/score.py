"""Compute unbiased polynomial KID using torchvision Inception-v3 features."""

import json
from pathlib import Path

import numpy as np
from torchvision.models import Inception_V3_Weights

from evaluation.inception_kid import features, kid, load_model
from evaluation.scenedreamer_kid.evaluate import REFERENCES, SEEDS


def score(root, device="cuda"):
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = load_model(device)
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
