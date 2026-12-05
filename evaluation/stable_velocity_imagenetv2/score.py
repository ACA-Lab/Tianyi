"""Compute ImageNetV2 pool3 FID and KID for the 10,000 generated images."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from evaluation.imagenetv2_kid.score import extract_reference
from evaluation.pytorch_fid_features import (
    frechet_distance,
    load_inception,
    polynomial_kid,
)
from evaluation.stable_velocity_imagenetv2.evaluate import COUNT


@torch.inference_mode()
def features(model, paths):
    transform = transforms.Compose(
        [
            transforms.Resize(
                299, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True
            ),
            transforms.CenterCrop(299),
            transforms.ToTensor(),
        ]
    )
    chunks = []
    for start in range(0, len(paths), 64):
        tensors = []
        for path in paths[start : start + 64]:
            with Image.open(path) as image:
                tensors.append(transform(image.convert("RGB")))
        batch = torch.stack(tensors).cuda()
        chunks.append(model(batch)[0].flatten(1).cpu().numpy())
    return np.concatenate(chunks)


def main():
    root = Path("/outputs")
    generated = sorted((root / "generated").glob("*.png"))
    if [path.name for path in generated] != [
        f"{index:06d}.png" for index in range(COUNT)
    ]:
        raise ValueError(f"Expected {COUNT} numbered Stable Velocity images")

    reference_root = root / "reference"
    reference_root.mkdir(exist_ok=True)
    reference = sorted(reference_root.glob("*/*.jpeg"))
    if len(reference) != COUNT:
        extract_reference(reference_root)
        reference = sorted(reference_root.glob("*/*.jpeg"))
    if len(reference) != COUNT:
        raise ValueError(f"Expected {COUNT} ImageNetV2 reference images")

    model = load_inception("cuda")
    gen = features(model, generated)
    ref = features(model, reference)
    kid, kid_std = polynomial_kid(gen, ref)
    result = {
        "fid": frechet_distance(gen, ref),
        "kid_mean": kid,
        "kid_std": kid_std,
        "generated_count": len(gen),
        "reference_count": len(ref),
    }
    (root / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
