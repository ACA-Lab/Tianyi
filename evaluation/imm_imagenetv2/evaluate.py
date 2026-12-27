"""Evaluate the fixed 100-class IMM ImageNetV2 split with pool3 KID and FID."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from evaluation.imagenetv2_image_variations.prepare import ARCHIVE
from evaluation.pytorch_fid_features import (
    frechet_distance,
    load_inception,
    polynomial_kid,
)
from evaluation.tar_images import fetch_images
from tianyi.models.luma_imm.infer import generate, load_model

FIXTURES = Path(__file__).with_name("images.jsonl")


def center_crop(image, size=256):
    while min(image.size) >= 2 * size:
        image = image.resize(
            tuple(side // 2 for side in image.size), Image.Resampling.BOX
        )
    scale = size / min(image.size)
    image = image.resize(
        tuple(round(side * scale) for side in image.size), Image.Resampling.BICUBIC
    )
    x, y = ((side - size) // 2 for side in image.size)
    return image.crop((x, y, x + size, y + size))


def prepare_references(root, rows):
    directory = root / "reference"
    directory.mkdir(parents=True, exist_ok=True)
    paths = fetch_images(ARCHIVE, rows, root / "dataset")
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            center_crop(image.convert("RGB")).save(directory / f"{index:04d}.png")
    return directory


def generate_set(folder, rows, load, generate_images):
    folder.mkdir(parents=True, exist_ok=True)
    model, encoder, sampler = load()
    for start in range(0, len(rows), 4):
        labels = [row["class_id"] for row in rows[start : start + 4]]
        seeds = range(42 + start, 42 + start + len(labels))
        images = generate_images(model, encoder, sampler, labels, seeds)
        for position, image in enumerate(images, start):
            image.save(folder / f"{position:04d}.png")


@torch.inference_mode()
def features(model, root, count, device):
    paths = [root / f"{position:04d}.png" for position in range(count)]
    chunks = []
    for start in range(0, count, 16):
        tensors = []
        for path in paths[start : start + 16]:
            with Image.open(path) as image:
                tensors.append(to_tensor(image.convert("RGB")))
        batch = torch.stack(tensors).to(device)
        chunks.append(model(batch)[0].flatten(1).float().cpu().numpy())
    return np.concatenate(chunks)


def main(load=load_model, generate_images=generate, *, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    root = args.output_dir

    rows = [json.loads(line) for line in FIXTURES.read_text().splitlines()]
    reference = prepare_references(root, rows)
    generated = root / "generated"
    if not args.score_only:
        generate_set(generated, rows, load, generate_images)
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
    inception = load_inception(device)
    gen = features(inception, generated, len(rows), device)
    ref = features(inception, reference, len(rows), device)
    kid, kid_std = polynomial_kid(gen, ref, subset_size=50, device=device)
    result = {
        "kid_mean": kid,
        "kid_std": kid_std,
        "fid_secondary": frechet_distance(gen, ref),
        "generated_count": len(gen),
        "reference_count": len(ref),
    }
    (root / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
