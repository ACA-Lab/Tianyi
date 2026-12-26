"""Measure Set14 center-patch luminance PSNR, SSIM and RGB PSNR."""

import argparse
import json
import random
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluation.set14_sr.score import luma_ssim, luminance, psnr, split


def center_pair(source, reference):
    width, height = min(64, source.width), min(64, source.height)
    x, y = (source.width - width) // 2, (source.height - height) // 2
    patch = source.convert("RGB").crop((x, y, x + width, y + height))
    pixels = np.pad(
        np.asarray(patch), ((0, 64 - height), (0, 64 - width), (0, 0)), mode="edge"
    )
    target = reference.convert("RGB").crop(
        (4 * x, 4 * y, 4 * (x + width), 4 * (y + height))
    )
    return Image.fromarray(pixels), target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--platform", choices=("a100", "muxic500", "ascend910b"), default="a100"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    models = {
        "a100": "tianyi.models",
        "muxic500": "tianyi.platforms.MUXI_C500",
        "ascend910b": "tianyi.platforms.Ascend_910B",
    }
    infer = import_module(f"{models[args.platform]}.{args.model}.infer")
    torch.set_num_threads(4)
    model = infer.load_model()
    manifest = Path(__file__).parents[1] / "set14_sr/images.jsonl"
    images = [json.loads(line) for line in manifest.read_text().splitlines()]
    cache = args.output_dir / "inputs"
    low, high = split("LR_x4", images, cache), split("HR", images, cache)
    results = []
    with (args.output_dir / "images.jsonl").open("w") as scores:
        for pos, (src, ref) in enumerate(zip(low, high)):
            seed = 42 + pos
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            with Image.open(src) as source, Image.open(ref) as reference:
                patch, target = center_pair(source, reference)
            result = infer.upscale(model, patch).crop(
                (0, 0, target.width, target.height)
            )
            result.save(args.output_dir / ref.name)
            a, b = (
                np.asarray(img, dtype=np.float32)[4:-4, 4:-4]
                for img in (result, target)
            )
            y, target_y = luminance(a), luminance(b)
            row = {
                "image": ref.stem,
                "seed": seed,
                "psnr_y_db": psnr(y, target_y),
                "ssim_y": luma_ssim(y, target_y),
                "psnr_rgb_db": psnr(a, b),
            }
            results.append(row)
            scores.write(json.dumps(row) + "\n")
    metrics = {
        key: float(np.mean([row[key] for row in results]))
        for key in ("psnr_y_db", "ssim_y", "psnr_rgb_db")
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
