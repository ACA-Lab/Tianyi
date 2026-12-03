"""Score the 900 saved RGB reconstructions after removing 16 border pixels."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.div2k_grid_sr.data import patches


def rgb_ssim(pred, target):
    axis = np.arange(11, dtype=np.float32) - 5
    weights = np.exp(-(axis**2) / (2 * 1.5**2))
    weights /= weights.sum()

    def blur(image):
        for axis in (1, 0):
            windows = np.lib.stride_tricks.sliding_window_view(image, 11, axis=axis)
            image = np.tensordot(windows, weights, axes=([-1], [0])).astype(np.float32)
        return image

    x, y = pred.astype(np.float32), target.astype(np.float32)
    mx, my = blur(x), blur(y)
    vx, vy = blur(x * x) - mx * mx, blur(y * y) - my * my
    cov = blur(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(
        (
            ((2 * mx * my + c1) * (2 * cov + c2))
            / ((mx * mx + my * my + c1) * (vx + vy + c2))
        ).mean()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    results = []
    with (args.output_dir / "patches.jsonl").open("w") as scores:
        for name, _, reference in patches():
            with Image.open(args.output_dir / f"{name}.png") as image:
                pred = np.asarray(image.convert("RGB"))[16:-16, 16:-16]
            target = np.asarray(reference)[16:-16, 16:-16]
            mse = float(
                np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
            )
            result = {
                "patch": name,
                "psnr_rgb_db": 10 * math.log10(255**2 / mse) if mse else math.inf,
                "ssim_rgb": rgb_ssim(pred, target),
            }
            results.append(result)
            scores.write(json.dumps(result) + "\n")
    metrics = {
        key: float(np.mean([row[key] for row in results]))
        for key in ("psnr_rgb_db", "ssim_rgb")
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
