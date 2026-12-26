"""Measure RGB PSNR and SSIM on the 14 Set14 HR center crops."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

from evaluation.set14_center_sr.score import center_pair
from evaluation.set14_sr.score import split


def score(reference, reconstruction):
    a, b = np.asarray(reference), np.asarray(reconstruction)
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return {
        "psnr_rgb_db": 10 * math.log10(255**2 / max(mse, 1e-12)),
        "ssim_rgb": float(structural_similarity(a, b, channel_axis=2, data_range=255)),
    }


def references(cache):
    manifest = Path(__file__).parents[1] / "set14_sr/images.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    low, high = split("LR_x4", rows, cache), split("HR", rows, cache)
    for src, ref in zip(low, high, strict=True):
        with Image.open(src) as source, Image.open(ref) as reference:
            _, target = center_pair(source, reference)
        yield ref.name, target


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    output = args.output_dir / "reconstructions"
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = infer.load_model()
    results = []
    with (args.output_dir / "per_sample.jsonl").open("w") as stream:
        for position, (name, target) in enumerate(
            references(args.output_dir / "inputs")
        ):
            seed = 42 + position
            torch.manual_seed(seed)
            result = infer.reconstruct(model, target)
            result.save(output / name)
            row = {"image": name, "seed": seed, **score(target, result)}
            results.append(row)
            stream.write(json.dumps(row) + "\n")
    metrics = {"count": len(results)}
    for key in ("psnr_rgb_db", "ssim_rgb"):
        metrics[key] = float(np.mean([row[key] for row in results]))
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
