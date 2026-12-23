"""Compute mean PSNR over SpatialGen's 15 target views."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 512
PADDING = 2
VIEWS = 15


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64) / 255


def score(directory):
    reference = rgb(directory / "gt_tar_rgbs.png")
    result = rgb(directory / "pred_tar_rgbs.png")
    expected = (VIEWS * (SIZE + PADDING) + PADDING, SIZE + 2 * PADDING, 3)
    if reference.shape != expected or result.shape != expected:
        raise ValueError(f"Expected target-view grids with shape {expected}")
    views = []
    for index in range(VIEWS):
        y = PADDING + index * (SIZE + PADDING)
        difference = (
            reference[y : y + SIZE, PADDING : PADDING + SIZE]
            - result[y : y + SIZE, PADDING : PADDING + SIZE]
        )
        mse = float(np.mean(difference**2))
        views.append(
            {
                "target_position": index + 1,
                "mse": mse,
                "psnr_db": 10 * math.log10(1 / mse) if mse else math.inf,
            }
        )
    return {
        "mean_psnr_db": float(np.mean([view["psnr_db"] for view in views])),
        "per_view": views,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.grids)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["mean_psnr_db"])


if __name__ == "__main__":
    main()
