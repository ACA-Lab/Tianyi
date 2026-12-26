"""Compare each generated view distribution with the real GSO inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from evaluation.pytorch_fid_features import (
    frechet_distance,
    load_inception,
    polynomial_kid,
)

FIXTURES = Path(__file__).with_name("fixtures.json")


def read_image(path, view):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if view is None:
        return to_tensor(image)
    if image.size != (640, 960):
        raise ValueError(f"Expected a 640 × 960 six-view grid at {path}")
    row, col = divmod(view, 2)
    x, y = col * 320, row * 320
    return to_tensor(image.crop((x, y, x + 320, y + 320)))


@torch.inference_mode()
def extract(inception, paths, view=None, *, device="cuda"):
    features = []
    for offset in range(0, len(paths), 8):
        batch = [read_image(path, view) for path in paths[offset : offset + 8]]
        activation = inception(torch.stack(batch).to(device))[0]
        features.append(activation[:, :, 0, 0].float().cpu().numpy())
    return np.concatenate(features)


def score(output, device="cuda"):
    fixtures = json.loads(FIXTURES.read_text())
    filenames = [row["id"] + ".png" for row in fixtures]
    inception = load_inception(device)
    reference = extract(
        inception, [output / "inputs" / name for name in filenames], device=device
    )
    grids = [output / "grids" / name for name in filenames]
    scores = []
    for view in range(6):
        features = extract(inception, grids, view, device=device)
        kid, kid_std = polynomial_kid(
            features, reference, subset_size=50, seed=42 + view, device="cpu"
        )
        scores.append(
            {
                "view": view,
                "kid": kid,
                "kid_std": kid_std,
                "fid": frechet_distance(features, reference),
            }
        )
    result = {
        "sample_count": len(fixtures),
        "kid_mean_over_views": float(np.mean([view["kid"] for view in scores])),
        "kid_std_over_views": float(np.std([view["kid"] for view in scores], ddof=1)),
        "fid_mean_over_views": float(np.mean([view["fid"] for view in scores])),
        "views": scores,
    }
    report = json.dumps(result, indent=2)
    (output / "metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    score(Path("/outputs"), parser.parse_args().device)
