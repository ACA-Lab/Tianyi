"""Restore 64-pixel bicubic portraits and score both 256-pixel outputs in RGB."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.commons_portraits.data import references


def evaluate(infer, variant, directory):
    model = infer.load_model(variant)
    directory.mkdir(exist_ok=True)
    scores = []
    with (directory / "portraits.jsonl").open("w") as rows:
        for position, crop in references():
            target = crop.resize((256, 256), Image.Resampling.BICUBIC)
            low = target.resize((64, 64), Image.Resampling.BICUBIC)
            seed = 42 + position
            output = infer.upscale(model, low, seed=seed)
            output.save(directory / f"{position:03d}.png")
            diff = np.asarray(output, dtype=np.float64) - np.asarray(
                target, dtype=np.float64
            )
            mse = float(np.mean(diff**2))
            psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
            scores.append(psnr)
            rows.write(
                json.dumps(
                    {"position": position, "seed": seed, "mse": mse, "psnr_db": psnr}
                )
                + "\n"
            )
    return {"count": len(scores), "mean_psnr_db": sum(scores) / len(scores)}


def main(*, model_package="tianyi.models", variants=("v5", "diftune")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    metrics = {
        variant: evaluate(infer, variant, args.output_dir / variant)
        for variant in variants
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
