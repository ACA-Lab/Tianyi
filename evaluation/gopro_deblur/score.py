"""Score the 256-pixel GoPro test crops against paired sharp frames."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from evaluation.zip_members import download_member

ARCHIVE = "https://huggingface.co/datasets/snah/GOPRO_Large/resolve/592978466ae510d2734b199cad2fc79a346bda1c/GOPRO_Large.zip"


def center_crop(path):
    with Image.open(path) as image:
        left, top = (image.width - 256) // 2, (image.height - 256) // 2
        return image.convert("RGB").crop((left, top, left + 256, top + 256))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--platform", choices=("a100", "muxic500", "ascend910b"), default="a100"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    package = {
        "a100": "tianyi.models",
        "muxic500": "tianyi.platforms.MUXI_C500",
        "ascend910b": "tianyi.platforms.Ascend_910B",
    }[args.platform]
    infer = import_module(f"{package}.{args.model}.infer")
    model = infer.load_model()
    scores = []
    cache = args.output_dir / "GoPro"
    manifest = Path(__file__).with_name("frames.jsonl")
    with (
        requests.Session() as session,
        (args.output_dir / "images.jsonl").open("w") as rows,
    ):
        for line in manifest.read_text().splitlines():
            row = json.loads(line)
            name = row["key"] + ".png"
            blur, sharp = (
                center_crop(
                    download_member(
                        session, ARCHIVE, f"{role}/{name}", row[role], cache
                    )
                )
                for role in ("input", "reference")
            )
            result = infer.deblur(model, blur)
            result.save(args.output_dir / name)
            pred, target = (
                np.asarray(im, dtype=np.float32) / 255 for im in (result, sharp)
            )
            mse = float(np.mean((pred - target) ** 2))
            psnr = 10 * math.log10(1 / mse) if mse else math.inf
            rows.write(
                json.dumps({"frame": row["key"], "mse": mse, "psnr_rgb_db": psnr})
                + "\n"
            )
            scores.append(psnr)
    metrics = {"count": len(scores), "mean_psnr_db": sum(scores) / len(scores)}
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
