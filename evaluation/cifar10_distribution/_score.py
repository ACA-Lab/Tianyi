"""Compute pool3 FID and KID against the full official CIFAR-10 test batch."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from evaluation.clean_fid._reference import cifar_test_batch
from evaluation.pytorch_fid_features import (
    frechet_distance,
    load_inception,
    polynomial_kid,
)


def generated_images(paths):
    for path in paths:
        with Image.open(path) as image:
            yield image.convert("RGB")


@torch.inference_mode()
def embed(model, images, device):
    vectors = []
    while batch := list(itertools.islice(images, 128)):
        pixels = torch.stack([to_tensor(image) for image in batch]).to(device)
        vectors.append(model(pixels)[0].flatten(1).cpu().numpy())
    return np.concatenate(vectors)


def main(device="cuda", kid_device="cuda"):
    output = Path("/outputs")
    paths = sorted((output / "generated").glob("*.png"))
    expected = [f"{position:08d}.png" for position in range(10000)]
    if [path.name for path in paths] != expected:
        raise ValueError("Expected all 10,000 generated positions")

    model = load_inception(device)
    test = cifar_test_batch()[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    reference_images = (Image.fromarray(image) for image in test)
    generated = embed(model, generated_images(paths), device)
    reference = embed(model, reference_images, device)
    kid, kid_std = polynomial_kid(generated, reference, device=kid_device)
    result = {
        "fid": frechet_distance(generated, reference),
        "kid_mean": kid,
        "kid_std": kid_std,
        "generated_count": len(generated),
        "reference_count": len(reference),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    device = parser.parse_args().device
    main(device, device)
