"""Score the reference photos and C500 frames with Inception-v3 on CPU."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import Inception_V3_Weights, inception_v3

from evaluation.inception_kid import kid
from evaluation.scenedreamer_kid.evaluate import REFERENCES, SEEDS


@torch.inference_mode()
def score(root):
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = inception_v3(weights=weights).eval()
    model.transform_input = False
    model.fc = torch.nn.Identity()
    transform = weights.transforms()

    def features(paths):
        rows = []
        for path in paths:
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0)
            rows.append(model(tensor).numpy()[0])
        return np.asarray(rows, dtype=np.float64)

    refs = json.loads(REFERENCES.read_text())
    reference = features(root / "reference" / row["file"] for row in refs)
    generated = features(
        root / f"seed{seed}/camera_04/rgb_render/00000.png" for seed in SEEDS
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
