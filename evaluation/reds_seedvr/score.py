"""Score REDS validation sequence 027 restorations with RGB PSNR and SSIM."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.div2k_seedvr.score import rgb_metrics
from evaluation.reds_seedvr.data import frame_paths


def score_sequence(references, predictions, evidence):
    scores = []
    with evidence.open("w") as rows:
        for reference, prediction in zip(references, predictions, strict=True):
            with Image.open(reference) as target, Image.open(prediction) as result:
                psnr, ssim = rgb_metrics(target.convert("RGB"), result.convert("RGB"))
            scores.append((psnr, ssim))
            rows.write(
                json.dumps({"frame": reference.name, "psnr_db": psnr, "ssim": ssim})
                + "\n"
            )
    means = np.mean(scores, axis=0)
    medians = np.median(scores, axis=0)
    return {
        "frames": len(scores),
        "mean_psnr_db": float(means[0]),
        "mean_ssim": float(means[1]),
        "median_psnr_db": float(medians[0]),
        "median_ssim": float(medians[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    parser.add_argument(
        "--variant",
        choices=("standard", "sharp"),
        nargs="+",
        default=("standard", "sharp"),
    )
    args = parser.parse_args()
    references = frame_paths("reference")
    summary = {}
    for variant in args.variant:
        folder = args.output_dir / variant
        predictions = [folder / path.name for path in references]
        summary[variant] = score_sequence(
            references, predictions, folder / "frames.jsonl"
        )
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
