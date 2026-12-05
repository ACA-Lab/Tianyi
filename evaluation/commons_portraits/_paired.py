"""Prepare the frozen Commons portrait pairs and score restored images."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.commons_portraits.data import references
from evaluation.commons_portraits.score import rgb_metrics


def prepare(output):
    for folder in ("reference", "input"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    with (output / "requests.jsonl").open("w") as stream:
        for position, target in references():
            name = f"{position:03d}.png"
            target.save(output / "reference" / name)
            target.resize((128, 128), Image.Resampling.BICUBIC).save(
                output / "input" / name
            )
            request = {
                "image": str(output / "input" / name),
                "output": str(output / "restored" / name),
                "seed": 42 + position,
            }
            stream.write(json.dumps(request) + "\n")


def score(output):
    with (output / "per_sample.jsonl").open("w") as stream:
        scores = []
        for position in range(96):
            name = f"{position:03d}.png"
            with (
                Image.open(output / "reference" / name) as target,
                Image.open(output / "restored" / name) as restored,
            ):
                psnr, ssim = rgb_metrics(target.convert("RGB"), restored.convert("RGB"))
            scores.append((psnr, ssim))
            result = {"position": position, "psnr_db": psnr, "ssim": ssim}
            stream.write(json.dumps(result) + "\n")
    psnr, ssim = np.asarray(scores).T
    metrics = {
        "sample_count": len(scores),
        "mean_psnr_db": float(np.mean(psnr)),
        "median_psnr_db": float(np.median(psnr)),
        "mean_ssim": float(np.mean(ssim)),
        "median_ssim": float(np.median(ssim)),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    args = parser.parse_args()
    stage = prepare if args.stage == "prepare" else score
    stage(Path("/outputs"))
