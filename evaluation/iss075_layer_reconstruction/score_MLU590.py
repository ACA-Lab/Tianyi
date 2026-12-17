"""Decompose the ISS075 photographs and score the recomposed layers."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.iss075_layer_reconstruction.score import score_layers
from evaluation.nasa_iss075_sr.data import source_photos
from tianyi.platforms.MLU_590.qwen_image_layered_fp8.infer import (
    load_pipeline,
    split_layers,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", action="store_true")
    args = parser.parse_args()
    output = Path("/outputs")
    pipe, sampling = load_pipeline()
    rows = []
    for i, path in enumerate(source_photos()):
        folder = output / f"{i:02d}_seed{42 + i}"
        with Image.open(path) as original:
            if args.first or i > 0:
                split_layers(pipe, sampling, original, 42 + i, folder)
            if args.first:
                return
            metrics = score_layers(original, folder, sampling["resolution"])
        rows.append({"image": path.name, "seed": 42 + i, **metrics})
    means = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("mae_normalized", "psnr_db", "ssim", "white_matte_mae")
    }
    (output / "metrics.json").write_text(
        json.dumps({"samples": rows, "macro_mean": means}, indent=2) + "\n"
    )
    print(json.dumps(means))


if __name__ == "__main__":
    main()
