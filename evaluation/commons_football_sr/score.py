"""Restore the frozen bicubic inputs and score each image against its 512-pixel reference."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.commons_football_reconstruction.score import SOURCES
from evaluation.commons_portraits.data import references
from evaluation.commons_portraits.score import rgb_metrics


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    model = infer.load_model()
    scores = []
    with (args.output_dir / "portraits.jsonl").open("w") as rows:
        for position, reference in references(SOURCES, "commons2026-football"):
            seed = 42 + position
            low = reference.resize((128, 128), Image.Resampling.BICUBIC)
            output = infer.upscale(model, low, seed=seed)
            output.save(args.output_dir / f"{position:03d}.png")
            psnr, ssim = rgb_metrics(reference, output)
            scores.append((psnr, ssim))
            rows.write(
                json.dumps(
                    {"position": position, "seed": seed, "psnr_db": psnr, "ssim": ssim}
                )
                + "\n"
            )
    psnr, ssim = np.mean(scores, axis=0)
    result = {
        "count": len(scores),
        "mean_psnr_db": float(psnr),
        "mean_ssim": float(ssim),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
