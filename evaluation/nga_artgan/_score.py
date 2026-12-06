"""Score the archived ArtGAN protocol with PyTorch FID Inception pool3 features."""

import hashlib
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from evaluation.pytorch_fid_features import (
    frechet_distance,
    load_inception,
    polynomial_kid,
)

OUTPUT = Path("/outputs")


def reference_image(row):
    url = f"https://api.nga.gov/iiif/{row['image_id']}/full/!600,600/0/default.jpg"
    with (
        urlopen(url, timeout=30) as source,
        Image.open(BytesIO(source.read())) as image,
    ):
        raster = image.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)
    if hashlib.sha256(raster.tobytes()).hexdigest() != row["pixel_sha256"]:
        raise ValueError(f"NGA reference pixels changed: {row['image_id']}")
    return raster


def reference_images():
    path = Path(__file__).with_name("references.jsonl")
    with path.open() as manifest, ThreadPoolExecutor(max_workers=8) as executor:
        rows = map(json.loads, manifest)
        while batch := list(itertools.islice(rows, 64)):
            yield from executor.map(reference_image, batch)


def generated_images():
    for index in range(10000):
        with Image.open(OUTPUT / "generated" / f"{index:05d}.png") as image:
            if image.size != (64, 64):
                raise ValueError(
                    f"Unexpected native size for sample {index}: {image.size}"
                )
            yield image.convert("RGB")


@torch.inference_mode()
def embed(model, images, device):
    features = []
    while batch := list(itertools.islice(images, 64)):
        tensors = torch.stack([to_tensor(image) for image in batch]).to(device)
        features.append(model(tensors)[0].flatten(1).cpu().numpy())
    return np.concatenate(features)


def main(device="cuda", kid_device="cuda"):
    torch.set_num_threads(4)
    model = load_inception(device)
    generated = embed(model, generated_images(), device)
    reference = embed(model, reference_images(), device)
    mean, std = polynomial_kid(generated, reference, device=kid_device)
    metrics = {
        "kid_mean": mean,
        "kid_std": std,
        "fid": frechet_distance(generated, reference),
        "generated_count": len(generated),
        "reference_count": len(reference),
    }
    result = json.dumps(metrics, indent=2)
    (OUTPUT / "metrics.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
