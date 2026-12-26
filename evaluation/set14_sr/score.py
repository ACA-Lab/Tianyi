"""Measure luma PSNR, luma SSIM and RGB PSNR on the 14 released Set14 pairs."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import conv2d

from evaluation.tar_images import fetch_images

DATA = "https://huggingface.co/datasets/eugenesiow/Set14/resolve/5afcf80d267dba61cdfa9a32b1a6fe4cca57b6d7/data"


def split(variant, rows, directory):
    folder = f"Set14_{variant}"
    images = [
        {"path": f"{folder}/{row['id']}.png", "sha256": row[variant]} for row in rows
    ]
    return fetch_images(f"{DATA}/{folder}.tar.gz", images, directory)


def luminance(rgb):
    return (
        16 + (65.481 * rgb[..., 0] + 128.553 * rgb[..., 1] + 24.966 * rgb[..., 2]) / 255
    )


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 10 * math.log10(255**2 / mse) if mse else math.inf


def luma_ssim(a, b):
    x, y = (
        torch.from_numpy(np.ascontiguousarray(value))[None, None] for value in (a, b)
    )
    axis = torch.arange(11, dtype=torch.float32) - 5
    weights = torch.exp(-axis.square() / (2 * 1.5**2))
    weights /= weights.sum()

    def blur(tensor):
        return conv2d(
            conv2d(tensor, weights.view(1, 1, 1, 11)), weights.view(1, 1, 11, 1)
        )

    mx, my = blur(x), blur(y)
    vx = (blur(x * x) - mx * mx).clamp_min(0)
    vy = (blur(y * y) - my * my).clamp_min(0)
    cov = blur(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return (
        (
            ((2 * mx * my + c1) * (2 * cov + c2))
            / ((mx * mx + my * my + c1) * (vx + vy + c2))
        )
        .mean()
        .item()
    )


def main(*, model_package=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--platform", choices=("a100", "muxic500"), default="a100")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    models = {
        "a100": "tianyi.models",
        "muxic500": "tianyi.platforms.MUXI_C500",
    }
    package = model_package or models[args.platform]
    infer = import_module(f"{package}.{args.model}.infer")
    torch.set_num_threads(4)
    model = infer.load_model()
    scale = model.scale
    rows = [
        json.loads(line)
        for line in Path(__file__).with_name("images.jsonl").read_text().splitlines()
    ]
    cache = args.output_dir / "inputs"
    high, low = split("HR", rows, cache), split(f"LR_x{scale}", rows, cache)
    scores = []
    with (args.output_dir / "images.jsonl").open("w") as dest:
        for position, (reference, source) in enumerate(zip(high, low, strict=True)):
            torch.manual_seed(42 + position)
            with Image.open(source) as image:
                result = infer.upscale(model, image)
            result.save(args.output_dir / reference.name)
            with Image.open(reference) as image:
                hr = image.convert("RGB").crop((0, 0, result.width, result.height))
            a, b = (
                np.asarray(im, dtype=np.float32)[scale:-scale, scale:-scale]
                for im in (result, hr)
            )
            y, target_y = luminance(a), luminance(b)
            row = {
                "image": reference.stem,
                "psnr_y_db": psnr(y, target_y),
                "ssim_y": luma_ssim(y, target_y),
                "psnr_rgb_db": psnr(a, b),
            }
            dest.write(json.dumps(row) + "\n")
            scores.append(row)
    metrics = {
        key: float(np.mean([row[key] for row in scores]))
        for key in ("psnr_y_db", "ssim_y", "psnr_rgb_db")
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
