"""Compare four-layer recompositions with the original ISS075 photographs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from diffusers.pipelines.qwenimage.pipeline_qwenimage_layered import (
    calculate_dimensions,
)
from PIL import Image

from evaluation.nasa_iss075_sr.data import source_photos
from tianyi.models.qwen_image_layered_fp8.infer import decompose, load_pipeline


def gaussian(image):
    x = np.arange(-5, 6, dtype=np.float64)
    weights = np.exp(-(x**2) / (2 * 1.5**2))
    weights /= weights.sum()
    h, w = image.shape[:2]
    padded = np.pad(image, ((0, 0), (5, 5), (0, 0)), mode="reflect")
    horizontal = np.zeros_like(image)
    for i, weight in enumerate(weights):
        horizontal += weight * padded[:, i : i + w]
    padded = np.pad(horizontal, ((5, 5), (0, 0), (0, 0)), mode="reflect")
    result = np.zeros_like(image)
    for i, weight in enumerate(weights):
        result += weight * padded[i : i + h]
    return result


def gaussian_ssim(x, y):
    ux, uy = gaussian(x), gaussian(y)
    correction = 121 / 120
    vx = (gaussian(x * x) - ux**2) * correction
    vy = (gaussian(y * y) - uy**2) * correction
    cov = (gaussian(x * y) - ux * uy) * correction
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(
        (
            ((2 * ux * uy + c1) * (2 * cov + c2))
            / ((ux**2 + uy**2 + c1) * (vx + vy + c2))
        ).mean()
    )


def score_layers(original, output, resolution):
    size = calculate_dimensions(resolution**2, original.width / original.height)
    target = np.asarray(
        original.convert("RGBA").resize(size, Image.Resampling.LANCZOS).convert("RGB"),
        dtype=np.float64,
    )
    composite = Image.new("RGBA", size)
    for index in range(4):
        with Image.open(output / f"layer_{index:02d}.png") as layer:
            composite = Image.alpha_composite(composite, layer.convert("RGBA"))

    def flatten(color):
        background = Image.new("RGBA", size, color)
        return np.asarray(
            Image.alpha_composite(background, composite).convert("RGB"),
            dtype=np.float64,
        )

    black = flatten("black")
    err = target - black
    mse = float(np.mean(err**2))
    return {
        "mae_normalized": float(np.mean(np.abs(err)) / 255),
        "psnr_db": 10 * math.log10(255**2 / mse) if mse else math.inf,
        "ssim": gaussian_ssim(target, black),
        "white_matte_mae": float(np.mean(np.abs(target - flatten("white"))) / 255),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen_image_layered_fp8"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    pipe, sampling = load_pipeline()
    rows = []
    for i, path in enumerate(source_photos()):
        folder = args.output_dir / f"{i:02d}_seed{42 + i}"
        with Image.open(path) as original:
            decompose(pipe, sampling, original, 42 + i, folder)
            metrics = score_layers(original, folder, sampling["resolution"])
        rows.append({"image": path.name, "seed": 42 + i, **metrics})
    means = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("mae_normalized", "psnr_db", "ssim", "white_matte_mae")
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps({"samples": rows, "macro_mean": means}, indent=2) + "\n"
    )
    print(json.dumps(means))


if __name__ == "__main__":
    main()
