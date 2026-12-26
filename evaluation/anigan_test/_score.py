"""Score the frozen AniGAN testA subset with PyTorch FID and cubic KID."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_fid.fid_score import calculate_frechet_distance
from torchvision.transforms.functional import to_tensor

from evaluation.anigan_test.reference import fetch_references
from evaluation.pytorch_fid_features import (
    frechet_distance,
    load_inception,
    polynomial_kid,
)


@torch.inference_mode()
def features(paths, model, device):
    vectors = []
    for path in paths:
        with Image.open(path) as image:
            pixels = to_tensor(image.convert("RGB")).unsqueeze(0).to(device)
        vectors.append(model(pixels)[0].flatten().cpu().numpy())
    return np.stack(vectors)


def main(device="cuda"):
    output = Path("/outputs")
    generated_paths = sorted((output / "generated").glob("*.png"))
    if len(generated_paths) != 100:
        raise ValueError(f"Expected 100 anime faces, found {len(generated_paths)}")
    reference_paths = fetch_references(output / "references")
    evaluator = load_inception(device)
    generated = features(generated_paths, evaluator, device)
    reference = features(reference_paths, evaluator, device)
    if not str(device).startswith("mlu"):
        from evaluation.clean_fid.metrics import kid_subset_scores

        fid = calculate_frechet_distance(
            generated.mean(0),
            np.cov(generated, rowvar=False),
            reference.mean(0),
            np.cov(reference, rowvar=False),
        )
        kid = kid_subset_scores(
            generated.astype(np.float64),
            reference.astype(np.float64),
            subset_size=80,
            num_subsets=100,
            seed=42,
        )
        mean, std = float(kid.mean()), float(kid.std(ddof=1))
    else:
        fid = frechet_distance(generated, reference)
        mean, std = polynomial_kid(generated, reference, subset_size=80, device="cpu")
    result = {
        "fid": float(fid),
        "kid": mean,
        "kid_std": std,
        "generated_count": len(generated),
        "reference_count": len(reference),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?")
    args = parser.parse_args()
    device = (
        json.loads(args.config.read_text())["evaluation"]["device"]
        if args.config
        else "cuda"
    )
    main(device)
