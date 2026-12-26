"""Score 3× grayscale reconstructions before rounding to display pixels."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.commons_portraits.data import references


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    scores = []
    with (
        infer.load_model() as predict,
        (args.output_dir / "images.jsonl").open("w") as rows,
    ):
        for position, portrait in references():
            left, top = (portrait.width - 255) // 2, (portrait.height - 255) // 2
            target = portrait.convert("L").crop((left, top, left + 255, top + 255))
            low = target.resize((85, 85), Image.Resampling.BICUBIC)
            pixels = infer.upscale(predict, low)
            if pixels.shape != (255, 255) or not np.isfinite(pixels).all():
                raise ValueError(f"Invalid reconstruction for portrait {position}")
            mse = float(
                np.mean((pixels - np.asarray(target, dtype=np.float32) / 255) ** 2)
            )
            psnr = 10 * math.log10(1 / mse) if mse else math.inf
            name = f"{position:03d}.png"
            infer.to_image(pixels).save(args.output_dir / name)
            rows.write(json.dumps({"image": name, "mse": mse, "psnr_db": psnr}) + "\n")
            scores.append(psnr)
    metrics = {"count": len(scores), "mean_psnr_db": sum(scores) / len(scores)}
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
